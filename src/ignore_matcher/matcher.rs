//! Plain-Rust ignore matcher. No PyO3 types here, so `cargo test` can run it.
//!
//! Emulates the two modes the retired Python `chunkhound/utils/ignore_engine.py`
//! defined, now selected by the matcher's `Backend`:
//!
//! - `Backend::Python` (python mode): config excludes, then the
//!   governing `.gitignore` rules of each directory. A directory is governed by
//!   its nearest repo (`.git` dir or file) or, outside repos, by the
//!   workspace-root overlay when enabled. A nested repo (`.git` dir) is a strict
//!   boundary: parent rules do not apply to it, but a parent-ignored directory
//!   hides the repo below it. `.chignore` and `.git/info/exclude` are not read.
//! - `Backend::Libgit2` (libgit2 mode), only when `gitignore` is
//!   a source: config excludes first, then the nearest repo's nested
//!   `.gitignore`, `.git/info/exclude` and `core.excludesFile`. Paths outside a
//!   repo get no gitignore filtering. The git index is not consulted.
//!
//! Workspace config excludes apply across repository boundaries. Python mode
//! also matches config relative to the governing repository.
//!
//! A directory match lets a walk prune the entire subtree. A repo-local rule
//! cannot do that when a nested repo can admit files under its own rules, and
//! a config exclude cannot when a config `!` pattern can admit a path below.
//! Inside one scope the deepest `.gitignore` wins, then the last matching line.

use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::Match;
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Python,
    Libgit2,
}

impl Backend {
    /// Parses the `gitignore_backend` setting value. Unknown names yield `None`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "python" => Some(Self::Python),
            "libgit2" => Some(Self::Libgit2),
            _ => None,
        }
    }
}

const NONREPO_ENV: &str = "CHUNKHOUND_INDEXING__WORKSPACE_GITIGNORE_NONREPO";

pub struct IgnoreMatcher {
    root: PathBuf,
    /// The root as the caller spelled it, lexically absolutised. A caller may
    /// spell it through a symlink (on macOS `/var` is a symlink to
    /// `/private/var`), so a path under this spelling is respelled onto `root`
    /// rather than resolved away. See `resolve`.
    root_given: PathBuf,
    use_gitignore: bool,
    libgit2: bool,
    /// Config excludes as given. Compiled per base directory (see `config_for`).
    config_patterns: Vec<String>,
    /// Compiled config matchers by base directory (`None` = no patterns).
    config: RwLock<HashMap<PathBuf, Option<Arc<ConfigRules>>>>,
    workspace_gitignore: bool,
    /// Fallback global excludes file. Automatic mode lets each repository's
    /// local config override it; explicit mode is used by deterministic tests.
    global_excludes: Option<PathBuf>,
    auto_repo_excludes: bool,
    repo_excludes: RwLock<HashMap<PathBuf, Option<PathBuf>>>,
    /// Parsed ignore files keyed by `(path, match base)`, revalidated by
    /// `(mtime, size)` on use.
    cache: RwLock<HashMap<(PathBuf, PathBuf), CacheEntry>>,
}

struct CacheEntry {
    stamp: Option<FileStamp>,
    rules: Option<Arc<Gitignore>>,
}

/// `(mtime, size)` of a regular file. `None` for absent or non-file paths.
type FileStamp = (SystemTime, u64);

/// Config excludes compiled for one base directory.
struct ConfigRules {
    globs: Gitignore,
    negations: Vec<Negation>,
}

impl ConfigRules {
    /// Whether the excludes hide `rel`, a non-empty path relative to the base.
    /// A directory is hidden only when nothing below it can be re-included.
    fn hides(&self, rel: &Path, is_dir: bool) -> bool {
        self.globs
            .matched_path_or_any_parents(rel, is_dir)
            .is_ignore()
            && !(is_dir && self.negations.iter().any(|e| e.reaches_below(rel)))
    }
}

/// Where a config `!` pattern can match, judged by its leading components
/// without wildcards. Errs towards "can match", which only costs a walk.
struct Negation {
    prefix: PathBuf,
    /// The prefix is the whole pattern, so it matches that one path only.
    exact: bool,
}

impl Negation {
    fn parse(pattern: &str) -> Option<Self> {
        let body = pattern.strip_prefix('!')?.trim_end();
        let body = body.strip_suffix('/').unwrap_or(body);
        // As in a `.gitignore`, a pattern without a slash matches at any depth.
        if !body.contains('/') {
            return Some(Self {
                prefix: PathBuf::new(),
                exact: false,
            });
        }
        let parts: Vec<&str> = body.trim_start_matches('/').split('/').collect();
        let literal = parts
            .iter()
            .take_while(|part| !part.contains(['*', '?', '[', '{', '\\']))
            .count();
        Some(Self {
            prefix: parts[..literal].iter().collect(),
            exact: literal == parts.len(),
        })
    }

    fn reaches_below(&self, dir: &Path) -> bool {
        if self.exact {
            self.prefix != dir && self.prefix.starts_with(dir)
        } else {
            self.prefix.starts_with(dir) || dir.starts_with(&self.prefix)
        }
    }
}

/// Nested-repository probe results, owned by one walk so that a repository
/// created later is seen by the next one.
///
/// A probe has no depth limit: a repository below a cutoff would be pruned
/// while `should_index` still admits its files. A probe that finds a repository
/// also records the directories it finished without finding one, so a walk
/// lists each directory for probing at most once. Only directories ignored by a
/// repository's own rules are probed; workspace excludes, which include
/// `node_modules` and `target` by default, never are. Median probe in libgit2
/// mode, debug build, Linux, warm file cache:
///
/// | Ignored directory | Directories | Probe |
/// |---|---|---|
/// | `node_modules` (920 packages) | 9,521 | 119.5 ms |
/// | `target` | 2,491 | 32.5 ms |
#[derive(Default)]
pub struct RepoPresence(Mutex<HashMap<PathBuf, bool>>);

impl IgnoreMatcher {
    /// Builds a matcher. `workspace_root_only` is only consulted in python mode:
    /// `None` enables the overlay when no repo exists under root, or when
    /// `CHUNKHOUND_INDEXING__WORKSPACE_GITIGNORE_NONREPO` is truthy.
    pub fn new(
        root: &Path,
        sources: &[String],
        config_exclude: &[String],
        backend: Backend,
        workspace_root_only: Option<bool>,
    ) -> Self {
        let libgit2 = backend == Backend::Libgit2 && uses_gitignore(sources);
        let global = if libgit2 {
            ignore::gitignore::gitconfig_excludes_path().filter(|p| p.is_file())
        } else {
            None
        };
        Self::build(
            root,
            sources,
            config_exclude,
            backend,
            workspace_root_only,
            global,
            true,
        )
    }

    /// Same as `new`, with the `core.excludesFile` path given explicitly
    /// (libgit2 mode only; ignored in python mode). Test-only because normal
    /// construction must resolve repository-local configuration.
    #[cfg(test)]
    fn new_with_global_excludes(
        root: &Path,
        sources: &[String],
        config_exclude: &[String],
        backend: Backend,
        workspace_root_only: Option<bool>,
        global_excludes: Option<PathBuf>,
    ) -> Self {
        Self::build(
            root,
            sources,
            config_exclude,
            backend,
            workspace_root_only,
            global_excludes,
            false,
        )
    }

    fn build(
        root: &Path,
        sources: &[String],
        config_exclude: &[String],
        backend: Backend,
        workspace_root_only: Option<bool>,
        global_excludes: Option<PathBuf>,
        auto_repo_excludes: bool,
    ) -> Self {
        let root_given = lexical_abspath(root).unwrap_or_else(|| root.to_path_buf());
        let root = canonical_or_self(root);
        let use_gitignore = uses_gitignore(sources);
        let libgit2 = backend == Backend::Libgit2 && use_gitignore;
        let config_patterns = config_exclude.to_vec();
        let workspace_gitignore = if !use_gitignore || libgit2 {
            false
        } else {
            workspace_root_only.unwrap_or_else(|| {
                nonrepo_env_override(std::env::var(NONREPO_ENV).ok().as_deref()).unwrap_or(false)
                    || !has_repo_below(
                        &root,
                        build_patterns(&root, &config_patterns).as_ref(),
                        None,
                    )
            })
        };
        Self {
            root,
            root_given,
            use_gitignore,
            libgit2,
            config_patterns,
            config: RwLock::new(HashMap::new()),
            workspace_gitignore,
            global_excludes: if libgit2 { global_excludes } else { None },
            auto_repo_excludes: libgit2 && auto_repo_excludes,
            repo_excludes: RwLock::new(HashMap::new()),
            cache: RwLock::new(HashMap::new()),
        }
    }

    /// True when `path` is excluded by the active rules. Paths outside the root
    /// are never excluded (fail open).
    pub fn matches(&self, path: &Path, is_dir: bool) -> bool {
        self.matches_in_walk(path, is_dir, None)
    }

    /// `matches`, sharing nested-repository probes across one walk. A
    /// standalone call probes again.
    pub fn matches_in_walk(&self, path: &Path, is_dir: bool, repos: Option<&RepoPresence>) -> bool {
        let Some(abs) = self.resolve(path) else {
            return false;
        };
        // Workspace excludes reach through every repository boundary.
        if self.hit_config_base(&self.root, &abs, is_dir) {
            return true;
        }

        let Some(parent) = abs.parent() else {
            return false;
        };
        let (scope, scope_is_repo) = self.scope_of(parent);

        // Only look for nested repositories when a scope-local rule would
        // otherwise prune a directory. Files always use their own scope.
        let can_prune =
            || !is_dir || !has_repo_below(&abs, self.config_for(&self.root).as_deref(), repos);
        // The probe is needed only for rules that stop at a nested repository.
        // In libgit2 mode every repository rule does. In python mode only a
        // config exclude relative to the governing repository does (checked
        // next); a `.gitignore` rule also hides the repositories below the
        // directory it ignores, so it prunes without a probe.
        let gitignore_can_prune = || !self.libgit2 || can_prune();
        if !self.libgit2
            && scope_is_repo
            && scope != self.root
            && self.hit_config_base(&scope, &abs, is_dir)
            && can_prune()
        {
            return true;
        }

        // An ignored ancestor hides the path. Python repo mode walks every
        // ancestor (a parent rule reaches a nested repo below an ignored dir);
        // libgit2 mode asks only the nearest repo, so only ancestors inside it
        // count. A nested repo (`.git` dir) is never ignored by a parent.
        for dir in ancestors_below(&self.root, &abs) {
            if self.libgit2 && !dir.starts_with(&scope) {
                continue;
            }
            if dir.join(".git").is_dir() {
                continue;
            }
            let (dir_scope, dir_is_repo) = self.scope_of(dir.parent().unwrap_or(&self.root));
            if self.ignored_under(&dir_scope, dir_is_repo, &dir, true) {
                return gitignore_can_prune();
            }
        }

        if is_dir && abs.join(".git").is_dir() {
            return false;
        }
        self.ignored_under(&scope, scope_is_repo, &abs, is_dir) && gitignore_can_prune()
    }

    /// A negated config exclude can admit a file below an excluded directory.
    pub fn excludes_workspace_subtree(&self, directory: &Path) -> bool {
        !self.config_patterns.iter().any(|p| p.starts_with('!'))
            && self
                .in_tree_path(directory)
                .is_some_and(|abs| self.hit_config_base(&self.root, &abs, true))
    }

    /// Admission check for batch/realtime callers: the complement of `matches`
    /// for a path that is already on disk.
    pub fn should_index(&self, path: &Path) -> bool {
        let is_dir = path.is_dir();
        !self.matches(path, is_dir)
    }

    /// Resolve only after lexical admission. The second result requests an
    /// include-pattern check on a changed file target, never another DB lookup.
    ///
    /// A delete runs neither ignore rules nor the include check: the caller
    /// must already have admitted the name. Its parent may be gone too.
    pub fn realtime_target(
        &self,
        path: &Path,
        is_dir: bool,
        deleted: bool,
        logical_scope: bool,
    ) -> Option<(PathBuf, bool)> {
        let physical = |p: &Path| p.canonicalize().ok().or_else(|| resolve_physical(p));
        // A delete owns the old name. A replacement link at that name must
        // not redirect cleanup to a different file.
        let resolved = if deleted {
            physical(path.parent()?)?.join(path.file_name()?)
        } else {
            physical(path)?
        };
        let Some(relative) = path_strip_prefix(&resolved, &self.root) else {
            // Watchman validates the subscription, regardless of platform.
            return logical_scope.then(|| (path.to_owned(), false));
        };
        let target = respell(&self.root_given, &relative);
        if deleted || target == path {
            return Some((target, false));
        }
        if self.matches(&resolved, is_dir) {
            return None;
        }
        Some((target, !is_dir))
    }

    /// Return regular files (counted before file rules) and unreadable paths.
    /// Skip links, including a linked top. Polling resolves its root first.
    ///
    /// Directories are pruned by the ignore rules; the caller applies file
    /// rules and include patterns. Order is unspecified, so `limit` returns an
    /// arbitrary subset.
    ///
    /// Not built on the scanner's `WalkBuilder` traversal in `lib.rs`: that one
    /// counts errors without naming the paths, treats a vanished path as an
    /// error, follows a linked top, and has no candidate limit.
    pub fn walk_files(&self, top: &Path, limit: Option<usize>) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let mut files = Vec::new();
        let mut unreadable = Vec::new();
        if limit == Some(0) {
            return (files, unreadable);
        }
        let mut pending = vec![top.to_owned()];
        let repos = RepoPresence::default();
        while let Some(dir) = pending.pop() {
            if dir.is_symlink() || self.matches_in_walk(&dir, true, Some(&repos)) {
                continue;
            }
            let entries = match std::fs::read_dir(&dir) {
                Ok(entries) => entries,
                Err(e) if is_gone(&e) => continue,
                Err(_) => {
                    unreadable.push(dir);
                    continue;
                }
            };
            let mut listing_failed = false;
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(e) if is_gone(&e) => continue,
                    Err(_) => {
                        if !listing_failed {
                            listing_failed = true;
                            unreadable.push(dir.clone());
                        }
                        continue;
                    }
                };
                let kind = match entry.file_type() {
                    Ok(kind) => kind,
                    Err(e) if is_gone(&e) => continue,
                    Err(_) => {
                        unreadable.push(entry.path());
                        continue;
                    }
                };
                if kind.is_dir() {
                    pending.push(entry.path());
                } else if kind.is_file() {
                    files.push(entry.path());
                    if Some(files.len()) == limit {
                        return (files, unreadable);
                    }
                }
            }
        }
        (files, unreadable)
    }

    /// Decision for `x` using only the rules that govern it inside `scope`.
    fn ignored_under(&self, scope: &Path, scope_is_repo: bool, x: &Path, is_dir: bool) -> bool {
        if x == scope {
            return false;
        }
        let gitignore_on = if self.libgit2 {
            scope_is_repo
        } else if scope_is_repo {
            self.use_gitignore
        } else {
            self.workspace_gitignore
        };
        if !gitignore_on {
            return false;
        }
        let chain = self.chain(scope, x);
        let extras = if self.libgit2 && scope_is_repo {
            self.repo_extras(scope)
        } else {
            Vec::new()
        };
        decide(&chain, &extras, scope, x, is_dir)
    }

    /// `.gitignore` rules for every directory from `scope` down to `x`'s parent.
    fn chain(&self, scope: &Path, x: &Path) -> Vec<(PathBuf, Arc<Gitignore>)> {
        let mut out = Vec::new();
        for d in dirs_from_scope(scope, x) {
            if let Some(gi) = self.rules_for(&d.join(".gitignore"), &d) {
                out.push((d, gi));
            }
        }
        out
    }

    /// Repo-level rules that apply after nested `.gitignore` files (libgit2 only).
    fn repo_extras(&self, scope: &Path) -> Vec<Arc<Gitignore>> {
        let mut out = Vec::new();
        if let Some(info) = info_exclude_file(scope) {
            if let Some(gi) = self.rules_for(&info, scope) {
                out.push(gi);
            }
        }
        if let Some(excludes) = self.excludes_file_for(scope) {
            if let Some(gi) = self.rules_for(&excludes, scope) {
                out.push(gi);
            }
        }
        out
    }

    /// Effective `core.excludesFile` for this repository. Git resolves config
    /// precedence and includes; failures fall back to the discovered global file.
    fn excludes_file_for(&self, scope: &Path) -> Option<PathBuf> {
        if !self.auto_repo_excludes {
            return self.global_excludes.clone();
        }
        if let Ok(cache) = self.repo_excludes.read() {
            if let Some(hit) = cache.get(scope) {
                return hit.clone();
            }
        }
        let found =
            repo_config_excludes_file(scope).unwrap_or_else(|| self.global_excludes.clone());
        if let Ok(mut cache) = self.repo_excludes.write() {
            cache.insert(scope.to_path_buf(), found.clone());
        }
        found
    }

    fn hit_config_base(&self, base: &Path, abs: &Path, is_dir: bool) -> bool {
        let Some(cfg) = self.config_for(base) else {
            return false;
        };
        match abs.strip_prefix(base) {
            Ok(rel) if !rel.as_os_str().is_empty() => cfg.hides(rel, is_dir),
            _ => false,
        }
    }

    fn config_for(&self, base: &Path) -> Option<Arc<ConfigRules>> {
        if self.config_patterns.is_empty() {
            return None;
        }
        if let Ok(cache) = self.config.read() {
            if let Some(hit) = cache.get(base) {
                return hit.clone();
            }
        }
        let built = build_patterns(base, &self.config_patterns).map(Arc::new);
        if let Ok(mut cache) = self.config.write() {
            cache.insert(base.to_path_buf(), built.clone());
        }
        built
    }

    /// Parsed rules for `file`, re-read when its `(mtime, size)` changes.
    fn rules_for(&self, file: &Path, base: &Path) -> Option<Arc<Gitignore>> {
        let stamp = file_stamp(file);
        let key = (file.to_path_buf(), base.to_path_buf());
        if let Ok(cache) = self.cache.read() {
            if let Some(entry) = cache.get(&key) {
                if entry.stamp == stamp {
                    return entry.rules.clone();
                }
            }
        }
        let rules = stamp.and_then(|_| build_file(file, base)).map(Arc::new);
        if let Ok(mut cache) = self.cache.write() {
            cache.insert(
                key,
                CacheEntry {
                    stamp,
                    rules: rules.clone(),
                },
            );
        }
        rules
    }

    /// Nearest ancestor-or-self (within root) that holds `.git`; root otherwise.
    fn scope_of(&self, dir: &Path) -> (PathBuf, bool) {
        let mut cur = Some(dir);
        while let Some(d) = cur {
            if !d.starts_with(&self.root) {
                break;
            }
            if d.join(".git").exists() {
                return (d.to_path_buf(), true);
            }
            if d == self.root {
                break;
            }
            cur = d.parent();
        }
        (self.root.clone(), false)
    }

    /// The path ignore rules are evaluated on: where it sits under the root.
    ///
    /// A file reached through a symlink or junction inside the tree is matched
    /// by its location in the tree, as Git matches it, so `node_modules/` still
    /// excludes a linked package. Resolving first would match the link's target
    /// instead, which lies outside the tree, where no root-relative rule
    /// applies. A path that is not lexically under the root (already resolved,
    /// or spelled differently) is resolved as before. `root` is canonicalised,
    /// so a path given under a root spelled through a link is respelled under
    /// `root` and keeps its in-tree form, rather than being resolved away.
    ///
    /// Prefix comparison follows the host's path rules: case-folded on Windows
    /// (as Python's `PureWindowsPath.relative_to` did, which the pre-cutover
    /// engine used) and exact elsewhere.
    ///
    /// Mirrors Python's `_in_tree_path`, which the Python engine evaluated every
    /// ignore rule on before the Phase 6 cutover.
    fn resolve(&self, path: &Path) -> Option<PathBuf> {
        if let Some(abs) = self.in_tree_path(path) {
            return Some(abs);
        }
        let physical = resolve_physical(path)?;
        path_strip_prefix(&physical, &self.root).map(|rel| respell(&self.root, &rel))
    }

    /// `resolve` without following links.
    fn in_tree_path(&self, path: &Path) -> Option<PathBuf> {
        // `lexical_abspath` collapses `..` lexically, as Git does; that differs
        // from `resolve_physical` when the `..` follows a link.
        let lexical = lexical_abspath(path)?;
        // Respell the in-tree prefix onto the canonical `root`, keeping the
        // tail's own spelling, so the prefix checks downstream (against `root`
        // and the repo scope) line up even when the caller, or a junction path,
        // spelled the root in a different case. On a case-sensitive host the
        // comparison is exact, so this is the identity.
        if let Some(rel) = path_strip_prefix(&lexical, &self.root) {
            return Some(respell(&self.root, &rel));
        }
        path_strip_prefix(&lexical, &self.root_given).map(|rel| respell(&self.root, &rel))
    }
}

/// `info/exclude` of the repo at `repo`. For a `.git` file (linked worktree or
/// submodule) the gitdir is read from the pointer; a `commondir` file moves the
/// lookup to the shared git dir, where `info/exclude` lives. Fails open to `None`.
fn info_exclude_file(repo: &Path) -> Option<PathBuf> {
    let dot = repo.join(".git");
    let git_dir = if dot.is_dir() {
        dot
    } else if dot.is_file() {
        read_gitdir_pointer(&dot)?
    } else {
        return None;
    };
    let common_file = git_dir.join("commondir");
    let common = if common_file.exists() {
        let target = read_single_path_line(&common_file)?;
        git_dir.join(target)
    } else {
        git_dir
    };
    Some(common.join("info").join("exclude"))
}

/// Reads `gitdir: <path>` from a `.git` file. A relative path is relative to
/// the directory that holds the `.git` file.
fn read_gitdir_pointer(dot_git: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dot_git).ok()?;
    let line = text.strip_suffix("\n").unwrap_or(&text);
    let line = line.strip_suffix('\r').unwrap_or(line);
    let target = line.strip_prefix("gitdir: ")?;
    if target.is_empty() || target.contains('\n') {
        return None;
    }
    Some(dot_git.parent()?.join(target))
}

fn read_single_path_line(file: &Path) -> Option<OsString> {
    let text = std::fs::read_to_string(file).ok()?;
    let line = text.strip_suffix("\n").unwrap_or(&text);
    let line = line.strip_suffix('\r').unwrap_or(line);
    (!line.is_empty() && !line.contains('\n')).then(|| OsString::from(line))
}

/// Ask Git for the effective excludes path in one repository. The outer
/// `Option` distinguishes a successful lookup (including an explicitly empty
/// value) from an unavailable/failed lookup, which should use the fallback.
fn repo_config_excludes_file(repo: &Path) -> Option<Option<PathBuf>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "config",
            "--includes",
            "--null",
            "--path",
            "--get",
            "core.excludesFile",
        ])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .output()
        .ok()?;
    if output.status.success() {
        let path = git_output_path(output.stdout)?;
        return Some(path.map(|p| if p.is_absolute() { p } else { repo.join(p) }));
    }
    // Exit 1 means the key is unset. Other failures also fail open to the
    // already-discovered global fallback rather than affecting admission.
    None
}

fn git_output_path(mut bytes: Vec<u8>) -> Option<Option<PathBuf>> {
    if bytes.last() == Some(&0) {
        bytes.pop();
    }
    if bytes.is_empty() {
        return Some(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Some(Some(PathBuf::from(OsString::from_vec(bytes))))
    }
    #[cfg(not(unix))]
    {
        String::from_utf8(bytes)
            .ok()
            .map(|path| Some(PathBuf::from(path)))
    }
}

/// Python truth parsing for `CHUNKHOUND_INDEXING__WORKSPACE_GITIGNORE_NONREPO`:
/// stripped value not in "", "0", "false", "no". `None` when unset.
fn nonrepo_env_override(value: Option<&str>) -> Option<bool> {
    value.map(|v| !matches!(v.trim(), "" | "0" | "false" | "no"))
}

fn uses_gitignore(sources: &[String]) -> bool {
    sources.iter().any(|s| s == "gitignore")
}

/// Git precedence for one path: deepest applicable file first, then repo-level
/// rules. Only directories strictly above `x` apply to `x`.
fn decide(
    chain: &[(PathBuf, Arc<Gitignore>)],
    extras: &[Arc<Gitignore>],
    scope: &Path,
    x: &Path,
    is_dir: bool,
) -> bool {
    for (dir, gi) in chain.iter().rev() {
        if dir == x {
            continue;
        }
        let Ok(rel) = x.strip_prefix(dir) else {
            continue;
        };
        match gi.matched(rel, is_dir) {
            Match::Ignore(_) => return true,
            Match::Whitelist(_) => return false,
            Match::None => {}
        }
    }
    let Ok(rel) = x.strip_prefix(scope) else {
        return false;
    };
    for gi in extras {
        match gi.matched(rel, is_dir) {
            Match::Ignore(_) => return true,
            Match::Whitelist(_) => return false,
            Match::None => {}
        }
    }
    false
}

/// Directories strictly between `root` and `abs`, shallowest first.
fn ancestors_below(root: &Path, abs: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut cur = abs.parent();
    while let Some(d) = cur {
        if d == root || !d.starts_with(root) {
            break;
        }
        dirs.push(d.to_path_buf());
        cur = d.parent();
    }
    dirs.reverse();
    dirs
}

/// Directories from `scope` (inclusive) down to the parent of `abs`, shallowest first.
fn dirs_from_scope(scope: &Path, abs: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut cur = abs.parent();
    while let Some(d) = cur {
        if !d.starts_with(scope) {
            return Vec::new();
        }
        dirs.push(d.to_path_buf());
        if d == scope {
            break;
        }
        cur = d.parent();
    }
    dirs.reverse();
    dirs
}

fn file_stamp(file: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(file).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
    Some((mtime, meta.len()))
}

/// Parses one ignore file. Unreadable files and bad lines are skipped and
/// logged at debug level, as Python skips unreadable `.gitignore` files.
fn build_file(file: &Path, base: &Path) -> Option<Gitignore> {
    // Python reads .gitignore with errors="ignore": invalid byte sequences
    // are dropped, but one bad byte must not drop the whole file.
    let bytes = match std::fs::read(file) {
        Ok(b) => b,
        Err(err) => {
            log::debug!("ignore: cannot read {}: {err}", file.display());
            return None;
        }
    };
    let text = decode_drop_invalid(&bytes);
    let mut b = GitignoreBuilder::new(base);
    for line in text.lines() {
        if let Err(err) = b.add_line(Some(file.to_path_buf()), line) {
            log::debug!("ignore: skipping line in {}: {err}", file.display());
        }
    }
    match b.build() {
        Ok(g) if !g.is_empty() => Some(g),
        Ok(_) => None,
        Err(err) => {
            log::debug!(
                "ignore: could not build rules from {}: {err}",
                file.display()
            );
            None
        }
    }
}

fn build_patterns(root: &Path, patterns: &[String]) -> Option<ConfigRules> {
    let mut b = GitignoreBuilder::new(root);
    let has_negations = patterns.iter().any(|p| p.starts_with('!'));
    for p in patterns {
        if let Err(err) = b.add_line(None, p) {
            log::debug!("ignore: skipping config exclude {p:?}: {err}");
            continue;
        }
        // A contents glob such as **/node_modules/** also permits pruning
        // the directory itself unless config can re-include a descendant.
        if !has_negations && !p.starts_with('#') {
            if let Some(dir) = p.trim_end().strip_suffix("/**") {
                let dir = dir.trim_start_matches('/');
                if dir.is_empty() {
                    continue;
                }
                // A leading `\` stays: in `/\#x/` it still escapes the `#`.
                let anchored = format!("/{dir}/");
                if let Err(err) = b.add_line(None, &anchored) {
                    log::debug!("ignore: skipping directory glob {anchored:?}: {err}");
                }
            }
        }
    }
    match b.build() {
        Ok(globs) if !globs.is_empty() => Some(ConfigRules {
            globs,
            negations: patterns.iter().filter_map(|p| Negation::parse(p)).collect(),
        }),
        Ok(_) => None,
        Err(err) => {
            log::debug!("ignore: could not build config excludes: {err}");
            None
        }
    }
}

fn is_gone(error: &io::Error) -> bool {
    // TODO: match ErrorKind::NotADirectory instead of raw codes once
    // rust-version is 1.83 or later; it is unstable on 1.82.
    #[cfg(windows)]
    const NOT_A_DIRECTORY: i32 = 267; // ERROR_DIRECTORY
    #[cfg(not(windows))]
    const NOT_A_DIRECTORY: i32 = 20; // ENOTDIR on Linux, macOS and the BSDs
    error.kind() == ErrorKind::NotFound || error.raw_os_error() == Some(NOT_A_DIRECTORY)
}

/// Search real directories at or below `root`, pruning only workspace excludes.
///
/// A walk (`repos` given) treats an unreadable directory as if it held a
/// repository, so that the walk enters the tree and reports it. A standalone
/// check has nowhere to report it and skips it.
fn has_repo_below(root: &Path, config: Option<&ConfigRules>, repos: Option<&RepoPresence>) -> bool {
    if let Some(found) = repos.and_then(|r| r.0.lock().ok()?.get(root).copied()) {
        return found;
    }
    if !root.symlink_metadata().is_ok_and(|meta| meta.is_dir()) {
        return false;
    }
    let mut searched = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    let open = 'search: loop {
        let Some(dir) = stack.pop() else {
            break None;
        };
        if dir.join(".git").exists() {
            break Some(dir);
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            // Keep the tree open for the walk to report unreadable paths.
            Err(e) if repos.is_some() && !is_gone(&e) => break Some(dir),
            Err(_) => continue,
        };
        for entry in entries {
            let (entry, ft) = match entry.and_then(|e| e.file_type().map(|ft| (e, ft))) {
                Ok(pair) => pair,
                Err(e) if repos.is_some() && !is_gone(&e) => break 'search Some(dir),
                Err(_) => continue,
            };
            if !ft.is_dir() || entry.file_name() == ".git" {
                continue;
            }
            let child = entry.path();
            // `ignore` panics on an absolute path that is not under its root.
            let excluded = config.is_some_and(|cfg| {
                path_strip_prefix(&child, cfg.globs.path()).is_some_and(|rel| cfg.hides(&rel, true))
            });
            if excluded {
                continue;
            }
            stack.push(child);
        }
        if repos.is_some() {
            searched.push(dir);
        }
    };
    if let Some(mut cache) = repos.and_then(|r| r.0.lock().ok()) {
        match &open {
            Some(dir) => {
                // Depth first: everything searched so far is either above `dir`
                // or was finished without finding a repository.
                cache.extend(searched.into_iter().map(|d| (d, false)));
                for above in dir.ancestors().take_while(|a| a.starts_with(root)) {
                    cache.insert(above.to_path_buf(), true);
                }
            }
            // The walk prunes `root`, so nothing below it is asked about.
            None => {
                cache.insert(root.to_path_buf(), false);
            }
        }
    }
    open.is_some()
}

/// UTF-8 decoding equivalent to Python's `errors="ignore"`.
fn decode_drop_invalid(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
    }
    out
}

/// Whether path prefix comparison is case-insensitive on this host. Windows is,
/// and the pre-cutover Python engine compared case-insensitively there because
/// `PureWindowsPath.relative_to` does.
const CASE_INSENSITIVE_PATHS: bool = cfg!(windows);

/// Compare two path components the way the host filesystem does: case-folded
/// when `case_insensitive`, exact otherwise. ASCII folding covers drive letters
/// and the segments git and the callers spell; Windows' full upcase table is not
/// reproduced.
fn component_eq(a: &OsStr, b: &OsStr, case_insensitive: bool) -> bool {
    if case_insensitive {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    } else {
        a == b
    }
}

/// `Path::starts_with`, with the case rules selectable so both branches are
/// testable on one host.
fn path_starts_with_ci(path: &Path, prefix: &Path, case_insensitive: bool) -> bool {
    let mut path_components = path.components();
    for prefix_component in prefix.components() {
        match path_components.next() {
            Some(c)
                if component_eq(
                    c.as_os_str(),
                    prefix_component.as_os_str(),
                    case_insensitive,
                ) => {}
            _ => return false,
        }
    }
    true
}

/// `Path::strip_prefix`, with the case rules selectable.
fn path_strip_prefix_ci(path: &Path, prefix: &Path, case_insensitive: bool) -> Option<PathBuf> {
    if !path_starts_with_ci(path, prefix, case_insensitive) {
        return None;
    }
    let mut components = path.components();
    for _ in prefix.components() {
        components.next();
    }
    Some(components.as_path().to_path_buf())
}

/// `Path::strip_prefix` under the host's case rules.
fn path_strip_prefix(path: &Path, prefix: &Path) -> Option<PathBuf> {
    path_strip_prefix_ci(path, prefix, CASE_INSENSITIVE_PATHS)
}

/// Join a stripped remainder back onto `root`, keeping `root` itself when the
/// remainder is empty (`Path::join("")` would add a trailing separator).
fn respell(root: &Path, rel: &Path) -> PathBuf {
    if rel.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    }
}

/// Collapse `.` and `..` lexically, without following symlinks, like Python's
/// `os.path.abspath`.
///
/// This is what keeps a path's in-tree spelling when a component of it is a
/// link: `resolve_physical` would follow the link out of the tree, while Git
/// (and the Python engine) match such a path at its in-tree location.
fn lexical_abspath(path: &Path) -> Option<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(name) => out.push(name),
        }
    }
    Some(out)
}

/// Resolve symlinks and parent components in filesystem order, like
/// `Path.resolve(strict=False)`, while preserving a missing tail.
fn resolve_physical(path: &Path) -> Option<PathBuf> {
    const MAX_SYMLINKS: usize = 40;
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut resolved = PathBuf::new();
    let mut pending = Vec::new();
    queue_components(&absolute, &mut resolved, &mut pending);
    let mut followed = 0;

    while let Some(name) = pending.pop() {
        if name == "." {
            continue;
        }
        if name == ".." {
            resolved.pop();
            continue;
        }
        let candidate = resolved.join(&name);
        if let Ok(found) = candidate.canonicalize() {
            resolved = found;
            continue;
        }
        let is_symlink = std::fs::symlink_metadata(&candidate)
            .map(|meta| meta.file_type().is_symlink())
            .unwrap_or(false);
        if is_symlink {
            followed += 1;
            if followed > MAX_SYMLINKS {
                return None;
            }
            let target = std::fs::read_link(&candidate).ok()?;
            queue_components(&target, &mut resolved, &mut pending);
        } else {
            resolved = candidate;
        }
    }
    Some(resolved)
}

fn queue_components(path: &Path, resolved: &mut PathBuf, pending: &mut Vec<OsString>) {
    let mut names = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => resolved.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => names.push(OsString::from("..")),
            Component::Normal(name) => names.push(name.to_os_string()),
        }
    }
    pending.extend(names.into_iter().rev());
}

fn canonical_or_self(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        fs::write(p, text).expect("write");
    }

    fn git_init(root: &Path) {
        fs::create_dir_all(root.join(".git")).expect("git dir");
    }

    fn real_git_init(root: &Path) {
        fs::create_dir_all(root).expect("repo dir");
        let status = Command::new("git")
            .args(["init", "--quiet"])
            .arg(root)
            .status()
            .expect("run git init");
        assert!(status.success());
    }

    fn git_config(root: &Path, key: &str, value: &Path) {
        let status = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["config", "--local", key])
            .arg(value)
            .status()
            .expect("run git config");
        assert!(status.success());
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn m(root: &Path, backend: Backend, cfg: &[&str], srcs: &[&str]) -> IgnoreMatcher {
        IgnoreMatcher::new(root, &strings(srcs), &strings(cfg), backend, None)
    }

    const BOTH: [Backend; 2] = [Backend::Python, Backend::Libgit2];

    #[test]
    fn walk_files_prunes_links_and_excludes_but_reaches_nested_repos() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(&r.join("outer"));
        git_init(&r.join("outer/cache/inner"));
        write(r, "outer/cache/inner/app.py", "x");
        write(r, "outer/cache/junk/skip.py", "x");
        write(r, "main.py", "x");
        #[cfg(unix)]
        std::os::unix::fs::symlink(r, r.join("alias")).expect("loop");
        #[cfg(windows)]
        assert!(Command::new("cmd")
            .current_dir(r)
            .args(["/d", "/c", "mklink", "/J", "alias", r"outer\cache\inner"])
            .status()
            .expect("create junction")
            .success());
        let mx = m(r, Backend::Python, &["/cache/**"], &["gitignore"]);
        let (mut files, unreadable) = mx.walk_files(r, None);
        assert!(unreadable.is_empty());
        files.sort();
        assert_eq!(
            files,
            [r.join("main.py"), r.join("outer/cache/inner/app.py")]
        );
        assert!(mx.walk_files(&r.join("alias"), None).0.is_empty());
        assert_eq!(mx.walk_files(r, Some(1)).0.len(), 1);
    }

    #[test]
    fn walk_files_stops_at_the_exact_candidate_limit() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let mx = m(r, Backend::Python, &[], &[]);
        write(r, "one.py", "x");
        write(r, "two.py", "x");
        assert_eq!(mx.walk_files(r, Some(2)).0.len(), 2);
        assert_eq!(mx.walk_files(r, Some(1)).0.len(), 1);
        assert!(mx.walk_files(r, Some(0)).0.is_empty());
        assert!(mx.walk_files(&r.join("one.py"), None).1.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn logical_scope_keeps_external_children_under_the_requested_name() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path().join("repo");
        git_init(&r);
        write(t.path(), "outside/app.py", "x");
        std::os::unix::fs::symlink(t.path().join("outside"), r.join("linked")).expect("link");
        let mx = m(&r, Backend::Python, &[], &[]);
        let file = r.join("linked/app.py");
        assert_eq!(mx.realtime_target(&file, false, false, false), None);
        assert_eq!(
            mx.realtime_target(&file, false, false, true),
            Some((file, false))
        );
    }

    #[cfg(unix)]
    #[test]
    fn realtime_target_preserves_deletes_and_rejects_disallowed_writes() {
        use std::os::unix::fs::symlink;
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path().join("repo");
        write(&r, "hidden/secret.py", "x");
        write(t.path(), "outside.py", "x");
        let alias = r.join("alias.py");
        symlink(r.join("hidden/secret.py"), &alias).expect("replacement");
        symlink(t.path().join("outside.py"), r.join("escape.py")).expect("escape");
        let mx = m(&r, Backend::Python, &["hidden/**"], &[]);
        assert_eq!(
            mx.realtime_target(&alias, false, true, false),
            Some((alias.clone(), false))
        );
        assert_eq!(mx.realtime_target(&alias, false, false, false), None);
        assert_eq!(
            mx.realtime_target(&r.join("escape.py"), false, false, false),
            None
        );
    }

    #[test]
    fn realtime_target_keeps_a_delete_whose_parents_are_gone() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path().canonicalize().expect("root");
        let mx = m(&r, Backend::Python, &[], &[]);
        for name in ["gone/app.py", "gone/deep/er/app.py"] {
            let path = r.join(name);
            assert_eq!(
                mx.realtime_target(&path, false, true, false),
                Some((path, false))
            );
        }
    }

    #[test]
    fn ignored_directory_stays_open_for_a_repo_at_any_depth() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "near/\nfar/\n");
        git_init(&r.join("near/github.com/org/repo"));
        git_init(&r.join("far/a/b/c/repo"));
        let repo_free = ["far/a/before", "far/a/b/zz", "near/github.com/org/docs"];
        for path in repo_free {
            fs::create_dir_all(r.join(path)).expect("mkdir");
        }
        let mx = m(r, Backend::Libgit2, &[], &["gitignore"]);
        let walk = RepoPresence::default();
        let open = ["near", "far", "near/github.com", "far/a/b/c", "far/a"];
        for path in open.into_iter().chain(repo_free) {
            let dir = r.join(path);
            let fresh = mx.matches(&dir, true);
            assert_eq!(fresh, repo_free.contains(&path), "{path}");
            assert_eq!(mx.matches_in_walk(&dir, true, Some(&walk)), fresh);
        }
    }

    #[test]
    fn repo_probe_outside_the_config_root_matches_nothing() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(&r.join("probed/skip/repo"));
        let patterns = strings(&["skip/"]);
        let own = build_patterns(&r.join("probed"), &patterns);
        let other = build_patterns(&r.join("other"), &patterns);
        assert!(!has_repo_below(&r.join("probed"), own.as_ref(), None));
        assert!(has_repo_below(&r.join("probed"), other.as_ref(), None));
    }

    #[test]
    fn contents_glob_prunes_only_without_negations() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let excluded = m(r, Backend::Python, &["X/**"], &[]);
        assert!(excluded.matches(&r.join("X"), true));
        let exceptions = m(r, Backend::Python, &["X/**", "!X/keep.py"], &[]);
        assert!(!exceptions.matches(&r.join("X"), true));
        assert!(!exceptions.matches(&r.join("X/keep.py"), false));
        assert!(exceptions.matches(&r.join("X/skip.py"), false));
    }

    #[test]
    fn negated_config_disables_workspace_subtree_exclusion() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let dir = r.join("cache");
        for backend in [Backend::Python, Backend::Libgit2] {
            let plain = m(r, backend, &["cache/"], &["gitignore"]);
            assert!(plain.excludes_workspace_subtree(&dir));
            let negated = m(r, backend, &["cache/", "!other/keep.py"], &["gitignore"]);
            assert!(!negated.excludes_workspace_subtree(&dir));
        }
    }

    #[test]
    fn gitignore_file_and_dir_rules() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.log\nbuild/\n");
        write(r, "a.log", "x");
        write(r, "build/x.py", "x");
        write(r, "keep.py", "x");
        let mx = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(mx.matches(&r.join("a.log"), false));
        assert!(mx.matches(&r.join("build"), true));
        assert!(!mx.matches(&r.join("keep.py"), false));
    }

    #[test]
    fn ignored_directory_hides_children() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "vendor/\n");
        write(r, "vendor/lib/deep/s.py", "x");
        for b in BOTH {
            let mx = m(r, b, &[], &["gitignore"]);
            assert!(mx.matches(&r.join("vendor/lib/deep/s.py"), false));
            assert!(!mx.should_index(&r.join("vendor/lib/deep/s.py")));
        }
    }

    #[test]
    fn deleted_path_under_ignored_directory_is_still_ignored() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "gone/\n");
        for b in BOTH {
            let mx = m(r, b, &[], &["gitignore"]);
            assert!(mx.matches(&r.join("gone/x.py"), false));
            assert!(mx.matches(&r.join("gone/deep/y.py"), false));
            assert!(!mx.matches(&r.join("other/x.py"), false));
        }
    }

    #[test]
    fn nested_gitignore_negation_and_anchoring() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.log\n");
        write(r, "sub/.gitignore", "!keep.log\n/only_here.txt\n");
        write(r, "sub/keep.log", "x");
        write(r, "sub/other.log", "x");
        write(r, "sub/only_here.txt", "x");
        write(r, "other/only_here.txt", "x");
        let mx = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(!mx.matches(&r.join("sub/keep.log"), false));
        assert!(mx.matches(&r.join("sub/other.log"), false));
        assert!(mx.matches(&r.join("sub/only_here.txt"), false));
        assert!(!mx.matches(&r.join("other/only_here.txt"), false));
    }

    #[test]
    fn character_class_and_question_mark() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "[ab].log\nq?.txt\n");
        for f in ["a.log", "c.log", "q1.txt", "q.txt"] {
            write(r, f, "x");
        }
        let mx = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(mx.matches(&r.join("a.log"), false));
        assert!(!mx.matches(&r.join("c.log"), false));
        assert!(mx.matches(&r.join("q1.txt"), false));
        assert!(!mx.matches(&r.join("q.txt"), false));
    }

    #[test]
    fn python_mode_ignores_info_exclude_and_chignore() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".git/info/exclude", "sec/\n");
        write(r, ".chignore", "*.tmp\n");
        write(r, "sec/a.key", "x");
        write(r, "a.tmp", "x");
        let mx = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(!mx.matches(&r.join("sec/a.key"), false));
        assert!(!mx.matches(&r.join("a.tmp"), false));
    }

    #[test]
    fn libgit2_mode_reads_info_exclude_and_ignores_chignore() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".git/info/exclude", "sec/\n");
        write(r, ".chignore", "*.tmp\n");
        write(r, "sec/a.key", "x");
        write(r, "pub/a.key", "x");
        write(r, "a.tmp", "x");
        let mx = m(r, Backend::Libgit2, &[], &["gitignore"]);
        assert!(mx.matches(&r.join("sec/a.key"), false));
        assert!(!mx.matches(&r.join("pub/a.key"), false));
        assert!(!mx.matches(&r.join("a.tmp"), false));
    }

    #[test]
    fn core_excludes_file_applies_in_libgit2_mode_only() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let global_dir = tempfile::tempdir().expect("global tmp");
        let global = global_dir.path().join("global_ignore");
        fs::write(&global, "*.secret\n").expect("global file");
        git_init(r);
        write(r, "a.secret", "x");
        write(r, "a.py", "x");
        let sources = strings(&["gitignore"]);
        let lg = IgnoreMatcher::new_with_global_excludes(
            r,
            &sources,
            &[],
            Backend::Libgit2,
            None,
            Some(global.clone()),
        );
        assert!(lg.matches(&r.join("a.secret"), false));
        assert!(!lg.matches(&r.join("a.py"), false));
        let py = IgnoreMatcher::new_with_global_excludes(
            r,
            &sources,
            &[],
            Backend::Python,
            None,
            Some(global),
        );
        assert!(!py.matches(&r.join("a.secret"), false));
    }

    #[test]
    fn core_excludes_file_applies_inside_nested_repos_in_libgit2_mode() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let global_dir = tempfile::tempdir().expect("global tmp");
        let global = global_dir.path().join("global_ignore");
        fs::write(&global, "*.secret\n").expect("global file");
        git_init(r);
        git_init(&r.join("inner"));
        write(r, "inner/b.secret", "x");
        let lg = IgnoreMatcher::new_with_global_excludes(
            r,
            &strings(&["gitignore"]),
            &[],
            Backend::Libgit2,
            None,
            Some(global),
        );
        assert!(lg.matches(&r.join("inner/b.secret"), false));
    }

    #[test]
    fn config_excludes_apply_in_both_modes() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, "pkg/node_modules/dep/index.js", "x");
        write(r, "src/app.min.js", "x");
        write(r, "src/app.js", "x");
        for b in BOTH {
            let mx = m(
                r,
                b,
                &["**/node_modules/**", "*.min.js"],
                &["gitignore", "config"],
            );
            assert!(mx.matches(&r.join("pkg/node_modules/dep/index.js"), false));
            assert!(mx.matches(&r.join("src/app.min.js"), false));
            assert!(!mx.matches(&r.join("src/app.js"), false));
        }
    }

    #[test]
    fn config_excludes_apply_to_nested_repos_inside_excluded_dirs() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        git_init(&r.join("node_modules/pkg"));
        write(r, "node_modules/pkg/index.js", "x");
        for b in BOTH {
            let mx = m(r, b, &["**/node_modules/**"], &["gitignore", "config"]);
            assert!(mx.matches(&r.join("node_modules/pkg/index.js"), false));
        }
    }

    #[test]
    fn config_directory_pattern_excludes_nested_repo_and_its_files() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        git_init(&r.join("inner"));
        write(r, "inner/a.py", "x");
        for b in BOTH {
            let mx = m(r, b, &["inner/"], &["gitignore", "config"]);
            assert!(mx.matches(&r.join("inner"), true));
            assert!(mx.matches(&r.join("inner/a.py"), false));
        }
    }

    #[test]
    fn ignored_directory_containing_nested_repo_hides_it_in_python_mode() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "vendor/\n");
        git_init(&r.join("vendor/a/b"));
        write(r, "vendor/a/b/x.py", "x");
        let py = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(py.matches(&r.join("vendor/a/b/x.py"), false));
        // libgit2 mode asks only the nearest repo, so the nested repo's own
        // rules decide; the parent `vendor/` rule does not reach it.
        let lg = m(r, Backend::Libgit2, &[], &["gitignore"]);
        assert!(!lg.matches(&r.join("vendor"), true));
        assert!(!lg.matches(&r.join("vendor/a/b/x.py"), false));
    }

    #[test]
    fn libgit2_config_excludes_fail_open_outside_repo() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        write(r, ".gitignore", "*.log\n");
        write(r, "a.log", "x");
        write(r, "b.txt", "x");
        let mx = m(r, Backend::Libgit2, &["*.txt"], &["gitignore"]);
        assert!(!mx.matches(&r.join("a.log"), false));
        assert!(mx.matches(&r.join("b.txt"), false));
    }

    #[test]
    fn non_repo_root_gitignore_applies_only_in_python_mode_default() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        write(r, ".gitignore", "*.log\n");
        write(r, "a.log", "x");
        let py = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(py.matches(&r.join("a.log"), false));
        let lg = m(r, Backend::Libgit2, &[], &["gitignore"]);
        assert!(!lg.matches(&r.join("a.log"), false));
    }

    #[test]
    fn nested_repo_is_a_strict_boundary() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.txt\n");
        git_init(&r.join("inner"));
        write(r, "inner/a.txt", "x");
        for b in BOTH {
            let mx = m(r, b, &[], &["gitignore"]);
            assert!(mx.matches(&r.join("top.txt"), false));
            assert!(!mx.matches(&r.join("inner/a.txt"), false));
        }
    }

    #[test]
    fn edited_gitignore_is_read_again() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.log\n");
        write(r, "a.log", "x");
        write(r, "a.tmp", "x");
        let mx = m(r, Backend::Python, &[], &["gitignore"]);
        assert!(mx.matches(&r.join("a.log"), false));
        assert!(!mx.matches(&r.join("a.tmp"), false));

        // Same size, new content; the mtime is pushed forward so the change
        // is visible even on filesystems with coarse timestamps.
        write(r, ".gitignore", "*.tmp\n");
        let later = SystemTime::now() + Duration::from_secs(3600);
        fs::OpenOptions::new()
            .write(true)
            .open(r.join(".gitignore"))
            .and_then(|f| f.set_modified(later))
            .expect("set mtime");
        assert!(!mx.matches(&r.join("a.log"), false));
        assert!(mx.matches(&r.join("a.tmp"), false));
    }

    #[test]
    fn python_mode_matches_config_relative_to_nested_repo_root() {
        // Python repo mode compiles config per repo; libgit2 mode uses the
        // workspace root. Recorded in the design doc as a known difference.
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        git_init(&r.join("proj"));
        write(r, "proj/build/a.log", "x");
        write(r, "build/b.log", "x");
        let py = m(
            r,
            Backend::Python,
            &["build/*.log"],
            &["gitignore", "config"],
        );
        assert!(py.matches(&r.join("proj/build/a.log"), false));
        assert!(py.matches(&r.join("build/b.log"), false));
        let lg = m(
            r,
            Backend::Libgit2,
            &["build/*.log"],
            &["gitignore", "config"],
        );
        assert!(!lg.matches(&r.join("proj/build/a.log"), false));
        assert!(lg.matches(&r.join("build/b.log"), false));
    }

    #[test]
    fn non_utf8_gitignore_drops_invalid_bytes() {
        // Python reads .gitignore with errors="ignore", so invalid bytes are
        // removed rather than replacing the whole rule or inserting U+FFFD.
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        fs::write(r.join(".gitignore"), b"private\xff/\n*.tmp\n").expect("write");
        write(r, "private/a.py", "x");
        write(r, "private�/a.py", "x");
        write(r, "a.tmp", "x");
        for b in BOTH {
            let mx = m(r, b, &[], &["gitignore"]);
            assert!(mx.matches(&r.join("private/a.py"), false));
            assert!(!mx.matches(&r.join("private�/a.py"), false));
            assert!(mx.matches(&r.join("a.tmp"), false));
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_keeps_in_tree_spelling_and_dotdot_collapses_lexically() {
        use std::os::unix::fs::symlink;

        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "/target/secret.log\n/link/keep\n");
        write(r, "target/child/keep", "x");
        write(r, "target/secret.log", "x");
        symlink(r.join("target/child"), r.join("link")).expect("symlink");
        let mx = m(r, Backend::Python, &[], &["gitignore"]);

        // `..` collapses LEXICALLY, as `os.path.abspath` and git do: this is
        // root/secret.log, which no rule covers, so it is not ignored. Both the
        // pre-cutover Python engine and `git check-ignore` agree (rc 1), while
        // `Path.resolve()` would give target/secret.log, which IS ignored.
        assert!(!mx.matches(&r.join("link/../secret.log"), false));
        assert!(mx.matches(&r.join("target/secret.log"), false));

        // A path reached through the link is matched at its location IN the
        // tree, as git matches it, so a rule written against that spelling
        // applies. Resolving the link away first would yield target/child/keep,
        // which `/link/keep` does not match.
        assert!(mx.matches(&r.join("link/keep"), false));
        assert!(!mx.matches(&r.join("target/child/keep"), false));
    }

    #[cfg(unix)]
    #[test]
    fn root_spelled_through_a_symlink_keeps_the_in_tree_view() {
        use std::os::unix::fs::symlink;

        // Mirrors macOS, where the temporary directory is spelled through
        // /var -> /private/var: the caller's root spelling contains a symlink
        // while the matcher canonicalises the root internally. Without the
        // respelling in `resolve`, the lexical in-tree check misses and the path
        // is resolved physically, losing the in-tree view this migration
        // restored.
        let t = tempfile::tempdir().expect("tmp");
        let real = t.path().join("real");
        fs::create_dir(&real).expect("real");
        let root_via_link = t.path().join("rootlink");
        symlink(&real, &root_via_link).expect("root symlink");

        git_init(&real);
        write(&real, ".gitignore", "/link/keep\n/target/secret.log\n");
        write(&real, "target/child/keep", "x");
        write(&real, "target/secret.log", "x");
        symlink(real.join("target/child"), real.join("link")).expect("inner symlink");

        // The engine is built with the root spelled through the link, which is
        // what a caller that never resolved its target directory passes.
        let mx = m(&root_via_link, Backend::Python, &[], &["gitignore"]);

        // A rule written against the link's in-tree spelling applies behind it.
        assert!(mx.matches(&root_via_link.join("link/keep"), false));
        // And `..` still collapses lexically, as git and the Python engine do.
        assert!(!mx.matches(&root_via_link.join("link/../secret.log"), false));
    }

    #[test]
    fn repository_local_core_excludes_overrides_global_fallback() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path().join("repo");
        real_git_init(&r);
        let files = t.path().join("rules");
        fs::create_dir_all(&files).expect("rules dir");
        let global = files.join("global");
        let local = files.join("local");
        fs::write(&global, "*.global\n").expect("global rules");
        fs::write(&local, "*.local\n").expect("local rules");
        git_config(&r, "core.excludesFile", &local);
        write(&r, "a.global", "x");
        write(&r, "a.local", "x");

        let mx = IgnoreMatcher::build(
            &r,
            &strings(&["gitignore"]),
            &[],
            Backend::Libgit2,
            None,
            Some(global),
            true,
        );
        assert!(mx.matches(&r.join("a.local"), false));
        assert!(!mx.matches(&r.join("a.global"), false));
    }

    #[test]
    fn nested_repositories_use_their_own_core_excludes_files() {
        let t = tempfile::tempdir().expect("tmp");
        let outer = t.path().join("outer");
        let inner = outer.join("inner");
        real_git_init(&outer);
        real_git_init(&inner);
        let outer_rules = t.path().join("outer-ignore");
        let inner_rules = t.path().join("inner-ignore");
        fs::write(&outer_rules, "*.outer\n").expect("outer rules");
        fs::write(&inner_rules, "*.inner\n").expect("inner rules");
        git_config(&outer, "core.excludesFile", &outer_rules);
        git_config(&inner, "core.excludesFile", &inner_rules);
        write(&outer, "a.outer", "x");
        write(&inner, "a.outer", "x");
        write(&inner, "a.inner", "x");

        let mx = m(&outer, Backend::Libgit2, &[], &["gitignore"]);
        assert!(mx.matches(&outer.join("a.outer"), false));
        assert!(!mx.matches(&inner.join("a.outer"), false));
        assert!(mx.matches(&inner.join("a.inner"), false));
    }

    #[test]
    fn gitignore_source_absent_disables_rules() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.log\n");
        write(r, "a.log", "x");
        let mx = m(r, Backend::Python, &[], &["config"]);
        assert!(!mx.matches(&r.join("a.log"), false));
    }

    #[test]
    fn linked_worktree_uses_common_dir_info_exclude() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        let main = r.join("main");
        git_init(&main);
        write(&main, ".git/info/exclude", "secret/\n");
        // Linked worktree: `.git` file with a relative gitdir, and a relative
        // `commondir` pointing back at the shared git dir.
        let wt_git = main.join(".git/worktrees/wt");
        fs::create_dir_all(&wt_git).expect("wt gitdir");
        fs::write(wt_git.join("commondir"), "../..\n").expect("commondir");
        let wt = r.join("wt");
        fs::create_dir_all(&wt).expect("wt");
        fs::write(wt.join(".git"), "gitdir: ../main/.git/worktrees/wt\n").expect("gitfile");
        write(&wt, "secret/a.key", "x");
        write(&wt, "pub/a.key", "x");
        let lg = m(&wt, Backend::Libgit2, &[], &["gitignore"]);
        assert!(lg.matches(&wt.join("secret/a.key"), false));
        assert!(!lg.matches(&wt.join("pub/a.key"), false));
    }

    #[test]
    fn broken_worktree_pointer_fails_open() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        fs::write(r.join(".git"), "gitdir: /nonexistent/gitdir\n").expect("gitfile");
        write(r, ".gitignore", "*.log\n");
        write(r, "a.log", "x");
        write(r, "b.txt", "x");
        let lg = m(r, Backend::Libgit2, &[], &["gitignore"]);
        assert!(lg.matches(&r.join("a.log"), false));
        assert!(!lg.matches(&r.join("b.txt"), false));
    }

    #[test]
    fn nonrepo_env_override_uses_python_truth_values() {
        assert_eq!(nonrepo_env_override(None), None);
        assert_eq!(nonrepo_env_override(Some("")), Some(false));
        assert_eq!(nonrepo_env_override(Some(" 0 ")), Some(false));
        assert_eq!(nonrepo_env_override(Some("no")), Some(false));
        assert_eq!(nonrepo_env_override(Some("1")), Some(true));
        assert_eq!(nonrepo_env_override(Some("yes")), Some(true));
    }

    #[test]
    fn paths_outside_root_fail_open() {
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path();
        git_init(r);
        write(r, ".gitignore", "*.log\n");
        let other = tempfile::tempdir().expect("tmp2");
        write(other.path(), "x.log", "x");
        let mx = m(r, Backend::Python, &["*.log"], &["gitignore", "config"]);
        assert!(!mx.matches(&other.path().join("x.log"), false));
    }

    #[test]
    fn path_prefix_helpers_follow_the_case_flag() {
        // Both branches are exercised on one host: the flag is what Windows
        // sets, and what the pre-cutover Python engine did through
        // `PureWindowsPath.relative_to`.
        let path = Path::new("/Root/Dir/keep.txt");
        let prefix = Path::new("/root/dir");

        // Case-sensitive (Unix): the flipped spelling is a different path.
        assert!(!path_starts_with_ci(path, prefix, false));
        assert_eq!(path_strip_prefix_ci(path, prefix, false), None);

        // Case-insensitive (Windows): the flipped spelling still prefixes, and
        // the remainder keeps the caller's spelling of the tail.
        assert!(path_starts_with_ci(path, prefix, true));
        assert_eq!(
            path_strip_prefix_ci(path, prefix, true),
            Some(PathBuf::from("keep.txt"))
        );

        // The comparison is component-aligned, not a raw string prefix: `dir`
        // must not prefix `dirx`.
        assert!(!path_starts_with_ci(
            Path::new("/root/dirx"),
            Path::new("/root/dir"),
            true
        ));
    }

    /// The same spelling with every ASCII letter's case flipped, so a caller on
    /// a case-insensitive host can name the root in a different case than it is
    /// stored on disk. ASCII-only on purpose: the prefix comparison folds ASCII
    /// case, so a Unicode case change could make the spelling unmatchable rather
    /// than differently-cased.
    #[cfg(windows)]
    fn flip_ascii_case(path: &Path) -> PathBuf {
        let flipped: String = path
            .to_string_lossy()
            .chars()
            .map(|c| {
                if c.is_ascii_lowercase() {
                    c.to_ascii_uppercase()
                } else if c.is_ascii_uppercase() {
                    c.to_ascii_lowercase()
                } else {
                    c
                }
            })
            .collect();
        PathBuf::from(flipped)
    }

    #[cfg(windows)]
    #[test]
    fn matches_through_a_case_flipped_root_spelling() {
        // Windows is case-insensitive, so a caller (or a junction path) may
        // spell the root in a different case than on disk. The component-wise
        // `strip_prefix` used to drop such a path and resolve it physically,
        // losing the in-tree view; Python's `PureWindowsPath.relative_to` did
        // not, and this mirrors it.
        let t = tempfile::tempdir().expect("tmp");
        let r = t.path().join("root");
        fs::create_dir_all(&r).expect("root");
        git_init(&r);
        write(&r, ".gitignore", "/link/keep\n");

        // `link` is a junction to a directory OUTSIDE the tree, so resolving this
        // path physically leaves the root, where no root-relative rule applies
        // and `resolve` returns nothing. That is what makes the assertion below
        // fail if the case-folded prefix check is removed: with a plain in-tree
        // directory (or an in-tree link) the physical fallback lands back inside
        // the root and the rule matches anyway, so the test passed either way.
        let outside = t.path().join("outside");
        fs::create_dir_all(&outside).expect("outside");
        fs::write(outside.join("keep"), "x").expect("write");
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(r.join("link"))
            .arg(&outside)
            .status()
            .expect("run mklink");
        assert!(status.success(), "mklink /J link -> outside");

        let mx = m(&r, Backend::Python, &[], &["gitignore"]);
        // Only the root prefix's case is flipped; the tail keeps its spelling so
        // the rule still matches once the prefix is recognised.
        let flipped_root = flip_ascii_case(&r);
        assert_ne!(
            flipped_root, r,
            "the flipped spelling must differ from the on-disk one, or the test \
             proves nothing"
        );
        let flipped = flipped_root.join("link").join("keep");
        assert!(mx.matches(&flipped, false));
    }
}
