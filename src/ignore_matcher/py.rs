//! PyO3 wrapper around the plain-Rust `IgnoreMatcher`. Owned `String`s cross
//! into `py.allow_threads`; construction (which may walk the tree) runs there
//! too. No `unwrap` on the boundary.

use super::matcher::{Backend, IgnoreMatcher};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::{Path, PathBuf};

#[pyclass(name = "IgnoreMatcher", module = "chunkhound_native")]
pub struct PyIgnoreMatcher {
    inner: IgnoreMatcher,
}

#[pymethods]
impl PyIgnoreMatcher {
    #[new]
    #[pyo3(signature = (root, sources, config_exclude, backend, workspace_root_only_gitignore=None))]
    fn new(
        py: Python<'_>,
        root: String,
        sources: Vec<String>,
        config_exclude: Vec<String>,
        backend: String,
        workspace_root_only_gitignore: Option<bool>,
    ) -> PyResult<Self> {
        let mode = Backend::parse(&backend).ok_or_else(|| {
            PyValueError::new_err(format!("unknown gitignore backend: {backend:?}"))
        })?;
        let inner = py.allow_threads(move || {
            IgnoreMatcher::new(
                Path::new(&root),
                &sources,
                &config_exclude,
                mode,
                workspace_root_only_gitignore,
            )
        });
        Ok(Self { inner })
    }

    #[pyo3(signature = (path, is_dir=false))]
    fn matches(&self, py: Python<'_>, path: String, is_dir: bool) -> bool {
        let inner = &self.inner;
        py.allow_threads(move || inner.matches(Path::new(&path), is_dir))
    }

    fn excludes_workspace_subtree(&self, py: Python<'_>, directory: String) -> bool {
        let inner = &self.inner;
        py.allow_threads(move || inner.excludes_workspace_subtree(Path::new(&directory)))
    }

    fn should_index(&self, py: Python<'_>, path: String) -> bool {
        let inner = &self.inner;
        py.allow_threads(move || inner.should_index(Path::new(&path)))
    }

    /// Return where an admitted event name leads, or None if it is rejected.
    ///
    /// The caller must admit the name first (`matches` and its include
    /// patterns). A delete resolves only the parent, which may be gone, and
    /// checks nothing else. A write whose target differs from the name is
    /// checked against the ignore rules and, for a file, against `include`.
    /// A target outside the root is rejected, unless `logical_scope` is set:
    /// then the name is returned as given. An exception from `include`
    /// propagates.
    fn realtime_target(
        &self,
        py: Python<'_>,
        path: PathBuf,
        is_dir: bool,
        deleted: bool,
        logical_scope: bool,
        include: PyObject,
    ) -> PyResult<Option<PathBuf>> {
        let inner = &self.inner;
        let result =
            py.allow_threads(move || inner.realtime_target(&path, is_dir, deleted, logical_scope));
        let Some((target, check_include)) = result else {
            return Ok(None);
        };
        if check_include && !include.call1(py, (&target,))?.is_truthy(py)? {
            return Ok(None);
        }
        Ok(Some(target))
    }

    /// Return regular file candidates and unreadable paths without following links.
    ///
    /// Ignored directories are pruned, but the caller must still filter each
    /// file with `matches` and its include patterns. Order is unspecified, so
    /// `limit` returns an arbitrary subset. A negative limit raises
    /// OverflowError.
    #[pyo3(signature = (top, limit=None))]
    fn walk_files(
        &self,
        py: Python<'_>,
        top: PathBuf,
        limit: Option<usize>,
    ) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let inner = &self.inner;
        py.allow_threads(move || inner.walk_files(&top, limit))
    }
}
