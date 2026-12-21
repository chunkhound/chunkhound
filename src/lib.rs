#![forbid(unsafe_code)]
// PyO3 0.22's #[pyfunction] macro emits a PyErr→PyErr .into() in its generated wrapper code,
// which clippy's useless_conversion lint flags. The allow must be crate-level because the lint
// fires in the proc-macro expansion, not in the function's textual body. Fixed upstream in PyO3 0.23+.
#![allow(clippy::useless_conversion)]
mod analytics;
mod cancellation;
mod database_coordination;
mod db;
mod embed;
mod error;
mod types;

mod ignore_matcher;
mod pipeline;

use crate::error::ScanError;
use crate::ignore_matcher::matcher::{Backend, IgnoreMatcher};
use ignore::gitignore::GitignoreBuilder;
use ignore::{WalkBuilder, WalkState};
use pyo3::prelude::*;
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Inputs for `scan_files` beyond the walk's own include/skip lists: what the
/// native `IgnoreMatcher` needs, plus the walk's depth limit. Grouped so
/// `scan_files_impl` stays within clippy's argument limit without an `allow`.
struct ScanInputs {
    sources: Option<Vec<String>>,
    gitignore_backend: Option<String>,
    workspace_root_only_gitignore: Option<bool>,
    /// Stop descending below this depth, where the scan root is depth 0. The
    /// parallel discovery path uses `Some(1)` to list the root directory's own
    /// files only: it hands every subdirectory to a worker, so the root's files
    /// must be enumerated without re-walking the subtrees. It applies the same
    /// include filter as a full scan, which a Python-side listing could not do
    /// without duplicating it (see `walk_directory_tree`'s `max_depth`).
    max_depth: Option<usize>,
}

#[pyfunction]
// PyO3 maps one Python parameter to one Rust argument, so this boundary function
// cannot group them into a struct without changing the Python signature.
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (root, extensions, skip_dirs=None, exclude_patterns=None, exact_names=None, include_all=false, sources=None, gitignore_backend=None, workspace_root_only_gitignore=None, max_depth=None))]
fn scan_files(
    py: Python<'_>,
    root: String,
    extensions: Vec<String>,
    skip_dirs: Option<Vec<String>>,
    exclude_patterns: Option<Vec<String>>,
    exact_names: Option<Vec<String>>,
    include_all: bool,
    sources: Option<Vec<String>>,
    gitignore_backend: Option<String>,
    workspace_root_only_gitignore: Option<bool>,
    max_depth: Option<usize>,
) -> PyResult<Vec<String>> {
    let inputs = ScanInputs {
        sources,
        gitignore_backend,
        workspace_root_only_gitignore,
        max_depth,
    };

    py.allow_threads(|| {
        scan_files_impl(
            root,
            extensions,
            skip_dirs,
            exclude_patterns,
            exact_names,
            include_all,
            inputs,
        )
    })
    .map_err(Into::into)
}

/// Like `scan_files`, but also returns the native walk's error count.
///
/// The batch-index discovery uses this so a run that tolerated an
/// unreadable subtree (the documented scanner behaviour) can still refuse to
/// treat its DB rows as orphans: an errored walk is `(files, errors>0)`, and
/// the coordinator then disables orphan removal for that run. Errors with
/// zero files still raise `ScanError::Incomplete` from the counted impl, so
/// that case fails closed as before.
#[pyfunction]
// PyO3 maps one Python parameter to one Rust argument, so this boundary
// function cannot group them into a struct without changing the Python
// signature (same reason as `scan_files` above).
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (root, extensions, skip_dirs=None, exclude_patterns=None, exact_names=None, include_all=false, sources=None, gitignore_backend=None, workspace_root_only_gitignore=None, max_depth=None))]
fn scan_files_with_errors(
    py: Python<'_>,
    root: String,
    extensions: Vec<String>,
    skip_dirs: Option<Vec<String>>,
    exclude_patterns: Option<Vec<String>>,
    exact_names: Option<Vec<String>>,
    include_all: bool,
    sources: Option<Vec<String>>,
    gitignore_backend: Option<String>,
    workspace_root_only_gitignore: Option<bool>,
    max_depth: Option<usize>,
) -> PyResult<(Vec<String>, u64)> {
    let inputs = ScanInputs {
        sources,
        gitignore_backend,
        workspace_root_only_gitignore,
        max_depth,
    };

    py.allow_threads(|| {
        scan_files_impl_counted(
            root,
            extensions,
            skip_dirs,
            exclude_patterns,
            exact_names,
            include_all,
            inputs,
        )
    })
    .map_err(Into::into)
}

/// Thin wrapper over `scan_files_impl_counted` that discards the walk-error
/// count, preserving the long-standing `scan_files` contract (and the unit
/// tests that call this directly).
fn scan_files_impl(
    root: String,
    extensions: Vec<String>,
    skip_dirs: Option<Vec<String>>,
    exclude_patterns: Option<Vec<String>>,
    exact_names: Option<Vec<String>>,
    include_all: bool,
    inputs: ScanInputs,
) -> Result<Vec<String>, ScanError> {
    scan_files_impl_counted(
        root,
        extensions,
        skip_dirs,
        exclude_patterns,
        exact_names,
        include_all,
        inputs,
    )
    .map(|(files, _walk_errors)| files)
}

/// Core file-discovery logic, decoupled from the PyO3/GIL boundary so it can be
/// unit-tested directly -- this crate's `extension-module` PyO3 feature means a
/// standalone `cargo test` binary can't construct a real `Python<'_>` token.
///
/// Returns `(files, walk_error_count)`.
fn scan_files_impl_counted(
    root: String,
    extensions: Vec<String>,
    skip_dirs: Option<Vec<String>>,
    exclude_patterns: Option<Vec<String>>,
    exact_names: Option<Vec<String>>,
    include_all: bool,
    inputs: ScanInputs,
) -> Result<(Vec<String>, u64), ScanError> {
    match std::fs::metadata(&root) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            return Err(ScanError::RootUnreadable {
                root: root.clone(),
                source: std::io::Error::other("path exists but is not a directory"),
            });
        }
        Err(source) => {
            return Err(ScanError::RootUnreadable {
                root: root.clone(),
                source,
            });
        }
    }

    let ext_set = Arc::new(
        extensions
            .into_iter()
            .map(|e| e.to_lowercase())
            .collect::<HashSet<String>>(),
    );
    let name_set = Arc::new(
        exact_names
            .unwrap_or_default()
            .into_iter()
            .collect::<HashSet<String>>(),
    );
    let skip_set = Arc::new(
        skip_dirs
            .unwrap_or_default()
            .into_iter()
            .collect::<HashSet<String>>(),
    );

    let config_exclude = exclude_patterns.unwrap_or_default();

    // The matcher is the one ignore implementation. The Python side always
    // passes a backend name it recognises (`python` / `libgit2` select a mode of
    // the same matcher), so discovery filters through the shared `IgnoreMatcher`
    // -- the same engine the realtime path builds and the batch walk pairs it
    // with. The legacy `git_ignore` walk survives only for a caller that passes
    // no recognised backend name.
    let matcher: Option<Arc<IgnoreMatcher>> = inputs
        .gitignore_backend
        .as_deref()
        .and_then(Backend::parse)
        .map(|backend| {
            let sources = inputs
                .sources
                .clone()
                .unwrap_or_else(|| vec!["gitignore".to_string()]);
            Arc::new(IgnoreMatcher::new(
                Path::new(&root),
                &sources,
                &config_exclude,
                backend,
                inputs.workspace_root_only_gitignore,
            ))
        });

    // Legacy path only: a root-relative gitignore built from the config
    // excludes, applied to files when no native backend was requested.
    let custom_gi = Arc::new(if matcher.is_some() || config_exclude.is_empty() {
        None
    } else {
        let mut b = GitignoreBuilder::new(&root);
        for p in &config_exclude {
            let _ = b.add_line(None, p);
        }
        b.build().ok()
    });

    let results: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let error_count = Arc::new(AtomicUsize::new(0));
    let first_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    WalkBuilder::new(&root)
        .git_ignore(matcher.is_none())
        .git_global(false)
        .git_exclude(false)
        .ignore(false)
        .hidden(false)
        .max_depth(inputs.max_depth)
        .build_parallel()
        .run(|| {
            let ext_set = Arc::clone(&ext_set);
            let name_set = Arc::clone(&name_set);
            let skip_set = Arc::clone(&skip_set);
            let matcher = matcher.clone();
            let custom_gi = Arc::clone(&custom_gi);
            let results = Arc::clone(&results);
            let error_count = Arc::clone(&error_count);
            let first_error = Arc::clone(&first_error);
            Box::new(move |result| {
                let entry = match result {
                    Ok(e) => e,
                    Err(e) => {
                        // Never let a swallowed walk error (permission denied,
                        // a briefly-unmounted path, a raced-out entry) look
                        // identical to "this subtree is genuinely empty" --
                        // the pipeline treats an empty scan as license to
                        // delete every DB row for files it didn't see.
                        error_count.fetch_add(1, Ordering::Relaxed);
                        let mut fe = first_error.lock().expect("first_error mutex poisoned");
                        if fe.is_none() {
                            *fe = Some(e.to_string());
                        }
                        return WalkState::Continue;
                    }
                };
                let ft = match entry.file_type() {
                    Some(t) => t,
                    None => return WalkState::Continue,
                };
                if ft.is_dir() {
                    // The scan root itself is never skipped by name: the caller
                    // asked for this directory, so `chunkhound index ~/proj/build`
                    // (or dist/target/venv) must still find its files. A skip
                    // list applies to subtrees *below* the root, which is depth
                    // 1 and deeper; `ignore` yields the root at depth 0. Skipping
                    // the root reported an empty scan for the whole workspace,
                    // which the pipeline treats as license to delete every DB
                    // row for the files it did not see.
                    if entry.depth() > 0 {
                        let name = entry.file_name().to_string_lossy();
                        if skip_set.contains(name.as_ref()) {
                            return WalkState::Skip;
                        }
                    }
                    // A native matcher treats an ignored directory as hiding
                    // everything below it, exactly as the Python engine does.
                    if let Some(m) = matcher.as_ref() {
                        if m.matches(entry.path(), true) {
                            return WalkState::Skip;
                        }
                    }
                    return WalkState::Continue;
                }
                if !ft.is_file() {
                    return WalkState::Continue;
                }
                let path = entry.path();
                match matcher.as_ref() {
                    Some(m) => {
                        if m.matches(path, false) {
                            return WalkState::Continue;
                        }
                    }
                    None => {
                        if let Some(ref gi) = *custom_gi {
                            if gi.matched(path, false).is_ignore() {
                                return WalkState::Continue;
                            }
                        }
                    }
                }
                let file_name = entry.file_name().to_string_lossy();
                let matched = include_all
                    || if let Some(ext) = path.extension() {
                        let ext_lower = ext.to_string_lossy().to_lowercase();
                        ext_set.contains(ext_lower.as_str())
                    } else {
                        false
                    }
                    || (!name_set.is_empty() && name_set.contains(file_name.as_ref()));
                if matched {
                    if let Some(s) = path.to_str() {
                        results
                            .lock()
                            .expect("results mutex poisoned")
                            .push(s.to_owned());
                    }
                }
                WalkState::Continue
            })
        });

    let results = Arc::try_unwrap(results)
        .expect("Arc still has live references after walk completed")
        .into_inner()
        .expect("results mutex poisoned");

    let n_errors = error_count.load(Ordering::Relaxed);
    if n_errors > 0 && results.is_empty() {
        // Only fail closed when the walk errors leave *nothing* to show for
        // it. A permission-denied subdirectory alongside otherwise-readable
        // content is an intentional, tested tolerance (see
        // test_permission_error_fallback in tests/test_parallel_discovery.py
        // -- the project treats an inaccessible subtree like an excluded
        // one, not a fatal error, as long as something else was still
        // found). But errors + zero files is indistinguishable from "this
        // project has no files at all", which callers treat as license to
        // delete every DB row -- that specific combination must never be
        // silently reported as an ordinary empty scan.
        let example = first_error
            .lock()
            .expect("first_error mutex poisoned")
            .clone()
            .unwrap_or_default();
        return Err(ScanError::Incomplete {
            root,
            count: n_errors,
            example,
        });
    }

    Ok((results, n_errors as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn create_file(dir: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, b"contents").unwrap();
        path
    }

    fn file_names(results: &[String]) -> HashSet<String> {
        results
            .iter()
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    }

    /// No native backend named: the legacy walk (what production uses today).
    fn no_inputs() -> ScanInputs {
        ScanInputs {
            sources: None,
            gitignore_backend: None,
            workspace_root_only_gitignore: None,
            max_depth: None,
        }
    }

    /// A native matcher backend, so `scan_files` filters through `IgnoreMatcher`.
    fn inputs(backend: Option<&str>) -> ScanInputs {
        ScanInputs {
            sources: Some(vec!["gitignore".to_string()]),
            gitignore_backend: backend.map(str::to_string),
            workspace_root_only_gitignore: None,
            max_depth: None,
        }
    }

    #[test]
    fn test_include_all_matches_unknown_and_extensionless_files() {
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "known.py");
        create_file(&tmp, "unknown.xyz");
        create_file(&tmp, "README");

        let results = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            true,
            no_inputs(),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["known.py", "unknown.xyz", "README"]
                .into_iter()
                .map(String::from)
                .collect::<HashSet<String>>(),
            "include_all=true must match every file regardless of the extensions passed in"
        );
    }

    #[test]
    fn test_include_all_still_respects_skip_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "top_level.py");
        let heavy_dir = tmp.path().join("node_modules");
        fs::create_dir(&heavy_dir).unwrap();
        fs::write(heavy_dir.join("inside.js"), b"contents").unwrap();

        let results = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec![],
            Some(vec!["node_modules".to_string()]),
            None,
            None,
            true,
            no_inputs(),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["top_level.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "include_all=true must not bypass skip_dirs pruning"
        );
    }

    #[test]
    fn test_skip_dirs_never_prunes_the_scan_root() {
        // Regression: a workspace that is itself named like a heavy directory
        // (`chunkhound index ~/proj/build`) was skipped at depth 0, so the whole
        // scan came back empty. An empty scan is treated downstream as license
        // to delete every DB row for the files it did not see.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("build");
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join("top.py"), b"contents").unwrap();
        fs::write(root.join("nested").join("deep.py"), b"contents").unwrap();
        // A subtree named like a heavy directory is still pruned.
        let heavy = root.join("node_modules");
        fs::create_dir(&heavy).unwrap();
        fs::write(heavy.join("inside.js"), b"contents").unwrap();

        let skip_dirs = Some(vec![
            "build".to_string(),
            "node_modules".to_string(),
            "dist".to_string(),
        ]);
        let expected: HashSet<String> = ["top.py".to_string(), "deep.py".to_string()]
            .into_iter()
            .collect();

        for inputs in [no_inputs(), inputs(Some("python")), inputs(Some("libgit2"))] {
            let results = scan_files_impl(
                root.to_string_lossy().into_owned(),
                vec!["py".to_string()],
                skip_dirs.clone(),
                None,
                None,
                false,
                inputs,
            )
            .unwrap();

            assert_eq!(
                file_names(&results),
                expected,
                "skip_dirs must prune subtrees below the scan root, never the root itself"
            );
        }
    }

    #[test]
    fn test_max_depth_one_lists_only_the_roots_own_files() {
        // The parallel discovery path enumerates the root directory's own files
        // separately, handing each subdirectory to a worker. That listing must
        // go through this same include filter -- a Python re-implementation
        // matched anchored patterns like `src/**/*.py` differently, so a file's
        // depth decided whether it was indexed.
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "top.py");
        create_file(&tmp, "nested/mid.py");
        create_file(&tmp, "nested/deeper/deep.py");

        let deep = ScanInputs {
            max_depth: Some(1),
            ..no_inputs()
        };
        let results = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            deep,
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["top.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "max_depth=1 must return the root's own files and nothing below them"
        );

        // The same scan without the cap still finds every file, so the cap is a
        // scope limit and not a filter change.
        let full = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        )
        .unwrap();
        assert_eq!(
            file_names(&full),
            ["top.py", "mid.py", "deep.py"]
                .into_iter()
                .map(String::from)
                .collect::<HashSet<String>>()
        );
    }

    #[test]
    fn test_include_all_still_respects_exclude_patterns() {
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "keep.dat");
        create_file(&tmp, "excluded.dat");

        let results = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec![],
            None,
            Some(vec!["excluded.dat".to_string()]),
            None,
            true,
            no_inputs(),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["keep.dat".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "include_all=true must not bypass custom exclude_patterns"
        );
    }

    #[test]
    fn test_include_all_false_preserves_existing_extension_filter() {
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "known.py");
        create_file(&tmp, "unknown.xyz");

        let results = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["known.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "default include_all=false must keep the existing extension allow-list behavior"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_error_with_zero_files_found_fails_closed() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let locked_dir = tmp.path().join("locked");
        fs::create_dir(&locked_dir).unwrap();
        fs::write(locked_dir.join("secret.py"), b"contents").unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();

        if fs::read_dir(&locked_dir).is_ok() {
            // Running as root (or another environment where permission bits
            // don't apply) -- the walk error under test can't be produced here.
            fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }

        let result = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        );

        // Restore permissions before asserting so tempdir cleanup always succeeds,
        // regardless of whether the assertion below panics.
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(
            result.is_err(),
            "a walk error that leaves zero files found must fail closed instead of \
             silently reporting an empty scan -- an empty scan is treated downstream \
             as license to delete every existing DB row"
        );
    }

    #[cfg(unix)]
    #[test]
    fn partial_scan_with_some_files_found_tolerates_the_error() {
        use std::os::unix::fs::PermissionsExt;

        // Mirrors tests/test_parallel_discovery.py::test_permission_error_fallback --
        // an inaccessible subdirectory alongside otherwise-readable content is an
        // intentional, tested tolerance (equivalent to an excluded subtree), not a
        // fatal error, as long as something else was still found.
        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "visible.py");
        let locked_dir = tmp.path().join("locked");
        fs::create_dir(&locked_dir).unwrap();
        fs::write(locked_dir.join("secret.py"), b"contents").unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();

        if fs::read_dir(&locked_dir).is_ok() {
            fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }

        let result = scan_files_impl(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        );

        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();

        let files = result.expect(
            "a scan that errors on part of the tree but still finds files elsewhere \
             must still succeed with the partial list, matching the project's existing \
             tolerance for inaccessible subtrees",
        );
        assert_eq!(
            file_names(&files),
            ["visible.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>()
        );
    }

    #[cfg(unix)]
    #[test]
    fn counted_scan_reports_walk_errors_alongside_partial_files() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        create_file(&tmp, "visible.py");
        let locked_dir = tmp.path().join("locked");
        fs::create_dir(&locked_dir).unwrap();
        fs::write(locked_dir.join("secret.py"), b"contents").unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();

        if fs::read_dir(&locked_dir).is_ok() {
            fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }

        let (files, walk_errors) = scan_files_impl_counted(
            tmp.path().to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        )
        .expect("a partial scan that still finds files must succeed");

        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(
            file_names(&files),
            ["visible.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>()
        );
        assert!(
            walk_errors > 0,
            "the tolerated permission error must be reported in the count, got {walk_errors}"
        );
    }

    #[test]
    fn nonexistent_root_fails_closed_with_root_unreadable() {
        let result = scan_files_impl(
            "/definitely/does/not/exist/chunkhound-test".to_string(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        );

        assert!(
            matches!(result, Err(ScanError::RootUnreadable { .. })),
            "a nonexistent root must fail closed with a RootUnreadable error, got: {result:?}"
        );
    }

    #[test]
    fn root_path_that_is_a_file_fails_closed_with_root_unreadable() {
        let tmp = tempfile::tempdir().unwrap();
        let file_path = create_file(&tmp, "not_a_dir.txt");

        let result = scan_files_impl(
            file_path.to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            no_inputs(),
        );

        assert!(
            matches!(result, Err(ScanError::RootUnreadable { .. })),
            "a root path that is a file (not a directory) must fail closed with a \
             RootUnreadable error, got: {result:?}"
        );
    }

    fn git_init(root: &Path) -> bool {
        // Returns false when `git` is not on PATH, so the caller can skip rather
        // than fail: these tests need a real repository, and a CI image without
        // git would otherwise break `cargo test`.
        match std::process::Command::new("git")
            .args(["init", "--quiet"])
            .arg(root)
            .output()
        {
            Ok(out) => out.status.success(),
            Err(_) => false,
        }
    }

    #[test]
    fn native_backend_scan_applies_repo_gitignore() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        if !git_init(root) {
            eprintln!("skipping native_backend_scan_applies_repo_gitignore: git not found");
            return;
        }
        fs::write(root.join(".gitignore"), "*.log\n").unwrap();
        create_file(&tmp, "a.log");
        create_file(&tmp, "keep.py");

        let results = scan_files_impl(
            root.to_string_lossy().into_owned(),
            vec!["py".to_string(), "log".to_string()],
            None,
            None,
            None,
            false,
            inputs(Some("python")),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["keep.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "a native-backend scan must drop gitignored files through the matcher"
        );
    }

    #[test]
    fn libgit2_backend_scan_reads_info_exclude() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        if !git_init(root) {
            eprintln!("skipping libgit2_backend_scan_reads_info_exclude: git not found");
            return;
        }
        fs::create_dir_all(root.join(".git/info")).unwrap();
        fs::write(root.join(".git/info/exclude"), "sec/\n").unwrap();
        fs::create_dir_all(root.join("sec")).unwrap();
        create_file(&tmp, "sec/a.py");
        create_file(&tmp, "pub/b.py");

        let results = scan_files_impl(
            root.to_string_lossy().into_owned(),
            vec!["py".to_string()],
            None,
            None,
            None,
            false,
            inputs(Some("libgit2")),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["b.py".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "libgit2-mode scan must drop .git/info/exclude paths (Phase 5 rebuild)"
        );
    }

    #[test]
    fn python_backend_scan_applies_nonrepo_root_overlay() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::write(root.join(".gitignore"), "*.tmp\n").unwrap();
        create_file(&tmp, "a.tmp");
        create_file(&tmp, "b.txt");

        let results = scan_files_impl(
            root.to_string_lossy().into_owned(),
            vec!["tmp".to_string(), "txt".to_string()],
            None,
            None,
            None,
            false,
            inputs(Some("python")),
        )
        .unwrap();

        assert_eq!(
            file_names(&results),
            ["b.txt".to_string()]
                .into_iter()
                .collect::<HashSet<String>>(),
            "python-mode scan must apply the non-repo root-only gitignore overlay"
        );
    }
}

#[pymodule]
fn chunkhound_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Initialize pyo3-log (Rust logs → Python logging)
    pyo3_log::init();

    m.add_function(wrap_pyfunction!(scan_files, m)?)?;
    m.add_function(wrap_pyfunction!(scan_files_with_errors, m)?)?;
    m.add_class::<ignore_matcher::PyIgnoreMatcher>()?;

    m.add_class::<cancellation::PipelineCancellationToken>()?;
    m.add(
        "PipelineCancelledError",
        m.py()
            .get_type_bound::<cancellation::PipelineCancelledError>(),
    )?;
    m.add_class::<pipeline::IndexingPipeline>()?;
    m.add_class::<pipeline::PipelineReport>()?;
    m.add_class::<pipeline::ParseCallConfig>()?;
    m.add_class::<analytics::AnalyticsRecorder>()?;
    database_coordination::python::register(m)?;

    Ok(())
}
