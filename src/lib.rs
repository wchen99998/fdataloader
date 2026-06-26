use hdf5::types::{FixedAscii, FloatSize, IntSize, TypeDescriptor, VarLenUnicode};
use hdf5::{Dataset, File, H5Type};
use ndarray::{s, Array1, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MANIFEST_NAME: &str = "fdataloader_shards.json";

fn to_py_runtime_error(err: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

fn validate_spectrum_shape(shape: &[usize], dataset_name: &str) -> PyResult<(usize, usize, usize)> {
    if shape.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} must be 3-D (rows, channels, peaks), got shape {shape:?}"
        )));
    }
    if shape[1] == 0 || shape[2] == 0 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} has invalid empty channel/peak dimensions: {shape:?}"
        )));
    }
    Ok((shape[0], shape[1], shape[2]))
}

fn validate_precursor_shape(
    shape: &[usize],
    expected_len: usize,
    dataset_name: &str,
) -> PyResult<()> {
    if shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} must be 1-D (rows,), got shape {shape:?}"
        )));
    }
    if shape[0] != expected_len {
        return Err(PyValueError::new_err(format!(
            "dataset {dataset_name:?} length {} does not match spectrum length {expected_len}",
            shape[0]
        )));
    }
    Ok(())
}

fn contiguous_runs(sorted_pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    if sorted_pairs.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut pair_start = 0usize;
    let mut run_start = sorted_pairs[0].1;
    let mut previous = run_start;
    for (pos, &(_, index)) in sorted_pairs.iter().enumerate().skip(1) {
        if index == previous + 1 {
            previous = index;
            continue;
        }
        runs.push((pair_start, run_start, previous + 1));
        pair_start = pos;
        run_start = index;
        previous = index;
    }
    runs.push((pair_start, run_start, previous + 1));
    runs
}

fn validate_stratum_edges(edges: &[f64]) -> PyResult<()> {
    if edges.is_empty() {
        return Err(PyValueError::new_err(
            "at least one stratum upper edge is required",
        ));
    }
    for &edge in edges {
        if !edge.is_finite() {
            return Err(PyValueError::new_err(
                "stratum upper edges must be finite numbers",
            ));
        }
    }
    for pair in edges.windows(2) {
        if pair[1] <= pair[0] {
            return Err(PyValueError::new_err(
                "stratum upper edges must be strictly increasing",
            ));
        }
    }
    Ok(())
}

fn stratum_for_value(value: f64, edges: &[f64]) -> usize {
    if !value.is_finite() {
        return edges.len();
    }
    for (index, edge) in edges.iter().enumerate() {
        if value <= *edge {
            return index;
        }
    }
    edges.len()
}

fn largest_remainder_allocation(available: &[usize], total: usize) -> PyResult<Vec<usize>> {
    let available_total = available
        .iter()
        .try_fold(0usize, |acc, value| acc.checked_add(*value))
        .ok_or_else(|| PyValueError::new_err("available row count overflowed"))?;
    if total > available_total {
        return Err(PyValueError::new_err(format!(
            "cannot allocate {total} rows from {available_total} available rows"
        )));
    }
    if total == 0 {
        return Ok(vec![0usize; available.len()]);
    }
    if total == available_total {
        return Ok(available.to_vec());
    }

    let scale = total as f64 / available_total as f64;
    let mut allocation = vec![0usize; available.len()];
    let mut remainders = Vec::with_capacity(available.len());
    let mut assigned = 0usize;
    for (index, &count) in available.iter().enumerate() {
        let quota = count as f64 * scale;
        let base = quota.floor() as usize;
        allocation[index] = base.min(count);
        assigned += allocation[index];
        remainders.push((quota - quota.floor(), index));
    }

    remainders.sort_by(|left, right| {
        right
            .0
            .partial_cmp(&left.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.1.cmp(&right.1))
    });

    let mut remaining = total - assigned;
    while remaining > 0 {
        let mut changed = false;
        for &(_, index) in &remainders {
            if allocation[index] >= available[index] {
                continue;
            }
            allocation[index] += 1;
            remaining -= 1;
            changed = true;
            if remaining == 0 {
                break;
            }
        }
        if !changed {
            return Err(PyRuntimeError::new_err(
                "failed to allocate rows with largest remainder",
            ));
        }
    }
    Ok(allocation)
}

fn shard_sizes_from_request(
    rows: usize,
    samples_per_shard: usize,
    total_samples: Option<usize>,
    num_shards: Option<usize>,
) -> PyResult<Vec<usize>> {
    if samples_per_shard == 0 {
        return Err(PyValueError::new_err("samples_per_shard must be positive"));
    }
    if let Some(total_samples) = total_samples {
        if total_samples == 0 {
            return Err(PyValueError::new_err("total_samples must be positive"));
        }
        let num_shards = num_shards.ok_or_else(|| {
            PyValueError::new_err("num_shards is required when total_samples is set")
        })?;
        if num_shards == 0 {
            return Err(PyValueError::new_err("num_shards must be positive"));
        }
        if total_samples > rows {
            return Err(PyValueError::new_err(format!(
                "requested {total_samples} sampled rows, but source contains {rows}"
            )));
        }
        if total_samples < num_shards {
            return Err(PyValueError::new_err(
                "total_samples must be at least num_shards",
            ));
        }
        let base_size = total_samples / num_shards;
        let remainder = total_samples % num_shards;
        return Ok((0..num_shards)
            .map(|shard_id| base_size + usize::from(shard_id < remainder))
            .collect());
    }

    if let Some(num_shards) = num_shards {
        if num_shards == 0 {
            return Err(PyValueError::new_err("num_shards must be positive"));
        }
        let requested = samples_per_shard
            .checked_mul(num_shards)
            .ok_or_else(|| PyValueError::new_err("requested sample count overflowed"))?;
        if requested > rows {
            return Err(PyValueError::new_err(format!(
                "requested {requested} sampled rows, but source contains {rows}"
            )));
        }
        return Ok(vec![samples_per_shard; num_shards]);
    }

    let num_shards = rows.div_ceil(samples_per_shard);
    Ok((0..num_shards)
        .map(|shard_id| samples_per_shard.min(rows - shard_id * samples_per_shard))
        .collect())
}

fn report_progress(
    label: &str,
    current: usize,
    total: usize,
    last_report: &mut Instant,
    interval: Option<Duration>,
) {
    let Some(interval) = interval else {
        return;
    };
    let now = Instant::now();
    if current < total && now.duration_since(*last_report) < interval {
        return;
    }
    let percent = if total == 0 {
        100.0
    } else {
        100.0 * current as f64 / total as f64
    };
    eprintln!("{label}: {current}/{total} rows ({percent:.2}%)");
    *last_report = now;
}

fn bounded_chunk_dynamic(preferred: &[usize], shape: &[usize]) -> Vec<usize> {
    preferred
        .iter()
        .zip(shape.iter())
        .map(|(&chunk, &dim)| chunk.max(1).min(dim.max(1)))
        .collect()
}

fn ensure_parent_groups(file: &File, dataset_name: &str) -> PyResult<()> {
    let parts: Vec<&str> = dataset_name.split('/').collect();
    if parts.len() <= 1 {
        return Ok(());
    }
    for depth in 1..parts.len() {
        let group_path = parts[..depth].join("/");
        if file.group(&group_path).is_ok() {
            continue;
        }
        file.create_group(&group_path)
            .map_err(to_py_runtime_error)?;
    }
    Ok(())
}

fn create_dataset_like(
    file: &File,
    dataset_name: &str,
    type_desc: &TypeDescriptor,
    shape: &[usize],
    chunk: &[usize],
    use_deflate: bool,
    gzip_level: u8,
) -> PyResult<Dataset> {
    ensure_parent_groups(file, dataset_name)?;
    let builder = file
        .new_dataset_builder()
        .empty_as(type_desc)
        .shape(shape)
        .chunk(chunk);
    if use_deflate {
        builder
            .deflate(gzip_level)
            .create(dataset_name)
            .map_err(to_py_runtime_error)
    } else {
        builder.create(dataset_name).map_err(to_py_runtime_error)
    }
}

fn flush_rank1_batch<T: H5Type + Clone>(
    outputs: &[Dataset],
    shard_sizes: &[usize],
    shard_offsets: &mut [usize],
    buffer: &mut Vec<T>,
) -> PyResult<()> {
    if buffer.is_empty() {
        return Ok(());
    }
    let array = Array1::from_vec(std::mem::take(buffer));
    let mut local_start = 0usize;
    while local_start < array.len() {
        let shard_id = shard_offsets
            .iter()
            .zip(shard_sizes.iter())
            .position(|(&written, &size)| written < size)
            .ok_or_else(|| PyRuntimeError::new_err("rank-1 copy exceeded shard sizes"))?;
        let shard_offset = shard_offsets[shard_id];
        let count = (array.len() - local_start).min(shard_sizes[shard_id] - shard_offset);
        let local_stop = local_start + count;
        let view = array.slice(s![local_start..local_stop]);
        outputs[shard_id]
            .write_slice(view, s![shard_offset..shard_offset + count])
            .map_err(to_py_runtime_error)?;
        shard_offsets[shard_id] += count;
        local_start = local_stop;
    }
    Ok(())
}

fn copy_selected_rank1<T: H5Type + Clone>(
    dataset_name: &str,
    source: &Dataset,
    outputs: &[Dataset],
    selected_chunks: &[(usize, usize)],
    shard_sizes: &[usize],
    batch_rows: usize,
    progress_interval: Option<Duration>,
) -> PyResult<()> {
    let mut shard_offsets = vec![0usize; shard_sizes.len()];
    let mut buffer = Vec::<T>::with_capacity(batch_rows.max(1));
    let mut copied_rows = 0usize;
    let total_rows: usize = selected_chunks.iter().map(|&(_, rows)| rows).sum();
    let mut last_report = Instant::now();
    for &(chunk_start, take_rows) in selected_chunks {
        let chunk_stop = chunk_start + take_rows;
        let values: Array1<T> = source
            .read_slice(s![chunk_start..chunk_stop])
            .map_err(to_py_runtime_error)?;
        buffer.extend(values.iter().cloned());
        copied_rows += take_rows;
        if buffer.len() >= batch_rows {
            flush_rank1_batch(outputs, shard_sizes, &mut shard_offsets, &mut buffer)?;
        }
        report_progress(
            &format!("copy-{dataset_name}"),
            copied_rows,
            total_rows,
            &mut last_report,
            progress_interval,
        );
    }
    flush_rank1_batch(outputs, shard_sizes, &mut shard_offsets, &mut buffer)?;
    report_progress(
        &format!("copy-{dataset_name}"),
        total_rows,
        total_rows,
        &mut last_report,
        progress_interval,
    );
    for (shard_id, (&written, &expected)) in shard_offsets.iter().zip(shard_sizes).enumerate() {
        if written != expected {
            return Err(PyRuntimeError::new_err(format!(
                "{dataset_name} shard {shard_id} wrote {written}, expected {expected}"
            )));
        }
    }
    Ok(())
}

fn flush_rank3_f64_batch(
    outputs: &[Dataset],
    shard_sizes: &[usize],
    shard_offsets: &mut [usize],
    channels: usize,
    peaks: usize,
    buffer: &mut Vec<f64>,
    rows_in_buffer: usize,
) -> PyResult<usize> {
    if rows_in_buffer == 0 {
        return Ok(0);
    }
    let array = Array3::from_shape_vec((rows_in_buffer, channels, peaks), std::mem::take(buffer))
        .map_err(to_py_runtime_error)?;
    let mut local_start = 0usize;
    while local_start < rows_in_buffer {
        let shard_id = shard_offsets
            .iter()
            .zip(shard_sizes.iter())
            .position(|(&written, &size)| written < size)
            .ok_or_else(|| PyRuntimeError::new_err("rank-3 copy exceeded shard sizes"))?;
        let shard_offset = shard_offsets[shard_id];
        let count = (rows_in_buffer - local_start).min(shard_sizes[shard_id] - shard_offset);
        let local_stop = local_start + count;
        let view = array.slice(s![local_start..local_stop, .., ..]);
        outputs[shard_id]
            .write_slice(view, s![shard_offset..shard_offset + count, .., ..])
            .map_err(to_py_runtime_error)?;
        shard_offsets[shard_id] += count;
        local_start = local_stop;
    }
    Ok(0)
}

fn copy_selected_rank3_f64(
    dataset_name: &str,
    source: &Dataset,
    outputs: &[Dataset],
    selected_chunks: &[(usize, usize)],
    shard_sizes: &[usize],
    channels: usize,
    peaks: usize,
    batch_rows: usize,
    progress_interval: Option<Duration>,
) -> PyResult<()> {
    let mut shard_offsets = vec![0usize; shard_sizes.len()];
    let row_width = channels
        .checked_mul(peaks)
        .ok_or_else(|| PyValueError::new_err("spectrum row is too large"))?;
    let mut buffer = Vec::<f64>::with_capacity(batch_rows.max(1) * row_width);
    let mut rows_in_buffer = 0usize;
    let mut copied_rows = 0usize;
    let total_rows: usize = selected_chunks.iter().map(|&(_, rows)| rows).sum();
    let mut last_report = Instant::now();
    for &(chunk_start, take_rows) in selected_chunks {
        let chunk_stop = chunk_start + take_rows;
        let values: Array3<f64> = source
            .read_slice(s![chunk_start..chunk_stop, .., ..])
            .map_err(to_py_runtime_error)?;
        let values_slice = values.as_slice_memory_order().ok_or_else(|| {
            PyRuntimeError::new_err("HDF5 rank-3 slice was not contiguous in memory order")
        })?;
        buffer.extend_from_slice(values_slice);
        rows_in_buffer += take_rows;
        copied_rows += take_rows;
        if rows_in_buffer >= batch_rows {
            rows_in_buffer = flush_rank3_f64_batch(
                outputs,
                shard_sizes,
                &mut shard_offsets,
                channels,
                peaks,
                &mut buffer,
                rows_in_buffer,
            )?;
        }
        report_progress(
            &format!("copy-{dataset_name}"),
            copied_rows,
            total_rows,
            &mut last_report,
            progress_interval,
        );
    }
    let remaining_rows = rows_in_buffer;
    let _ = flush_rank3_f64_batch(
        outputs,
        shard_sizes,
        &mut shard_offsets,
        channels,
        peaks,
        &mut buffer,
        remaining_rows,
    )?;
    report_progress(
        &format!("copy-{dataset_name}"),
        total_rows,
        total_rows,
        &mut last_report,
        progress_interval,
    );
    for (shard_id, (&written, &expected)) in shard_offsets.iter().zip(shard_sizes).enumerate() {
        if written != expected {
            return Err(PyRuntimeError::new_err(format!(
                "{dataset_name} shard {shard_id} wrote {written}, expected {expected}"
            )));
        }
    }
    Ok(())
}

fn copy_selected_dataset(
    dataset_name: &str,
    source: &Dataset,
    outputs: &[Dataset],
    selected_chunks: &[(usize, usize)],
    shard_sizes: &[usize],
    channels: usize,
    peaks: usize,
    progress_interval: Option<Duration>,
) -> PyResult<()> {
    let desc = source
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(to_py_runtime_error)?;
    let shape = source.shape();
    match (shape.len(), desc) {
        (1, TypeDescriptor::Integer(IntSize::U1)) => copy_selected_rank1::<i8>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::Integer(IntSize::U4)) => copy_selected_rank1::<i32>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::Integer(IntSize::U8)) => copy_selected_rank1::<i64>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::Float(FloatSize::U4)) => copy_selected_rank1::<f32>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::FixedAscii(3)) => copy_selected_rank1::<FixedAscii<3>>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::FixedAscii(8)) => copy_selected_rank1::<FixedAscii<8>>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            65_536,
            progress_interval,
        ),
        (1, TypeDescriptor::VarLenUnicode) => copy_selected_rank1::<VarLenUnicode>(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            16_384,
            progress_interval,
        ),
        (3, TypeDescriptor::Float(FloatSize::U8)) => copy_selected_rank3_f64(
            dataset_name,
            source,
            outputs,
            selected_chunks,
            shard_sizes,
            channels,
            peaks,
            8_192,
            progress_interval,
        ),
        (_, other) => Err(PyValueError::new_err(format!(
            "unsupported row-aligned dataset {dataset_name:?} with shape {shape:?} and dtype {other}"
        ))),
    }
}

fn copy_static_rank1<T: H5Type + Clone>(source: &Dataset, outputs: &[Dataset]) -> PyResult<()> {
    let values: Array1<T> = source.read_1d().map_err(to_py_runtime_error)?;
    for output in outputs {
        output.write(&values).map_err(to_py_runtime_error)?;
    }
    Ok(())
}

fn copy_static_dataset(source: &Dataset, outputs: &[Dataset], dataset_name: &str) -> PyResult<()> {
    let desc = source
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(to_py_runtime_error)?;
    let shape = source.shape();
    match (shape.len(), desc) {
        (1, TypeDescriptor::Integer(IntSize::U8)) => copy_static_rank1::<i64>(source, outputs),
        (1, TypeDescriptor::Float(FloatSize::U8)) => copy_static_rank1::<f64>(source, outputs),
        (1, TypeDescriptor::Boolean) => copy_static_rank1::<bool>(source, outputs),
        (1, TypeDescriptor::VarLenUnicode) => copy_static_rank1::<VarLenUnicode>(source, outputs),
        (_, other) => Err(PyValueError::new_err(format!(
            "unsupported static dataset {dataset_name:?} with shape {shape:?} and dtype {other}"
        ))),
    }
}

fn count_selected_strata(
    precursor: &Dataset,
    selected_chunks: &[(usize, usize)],
    shard_sizes: &[usize],
    stratum_upper_edges: &[f64],
) -> PyResult<Vec<Vec<usize>>> {
    let stratum_count = stratum_upper_edges.len() + 1;
    let mut out = vec![vec![0usize; stratum_count]; shard_sizes.len()];
    let mut shard_id = 0usize;
    let mut shard_offset = 0usize;
    for &(chunk_start, take_rows) in selected_chunks {
        let values: Array1<f32> = precursor
            .read_slice(s![chunk_start..chunk_start + take_rows])
            .map_err(to_py_runtime_error)?;
        for &value in values.iter() {
            while shard_id < shard_sizes.len() && shard_offset == shard_sizes[shard_id] {
                shard_id += 1;
                shard_offset = 0;
            }
            if shard_id >= shard_sizes.len() {
                return Err(PyRuntimeError::new_err(
                    "selected stratum count exceeded shard sizes",
                ));
            }
            let stratum = stratum_for_value(value as f64, stratum_upper_edges);
            out[shard_id][stratum] += 1;
            shard_offset += 1;
        }
    }
    Ok(out)
}

#[pyclass(unsendable)]
struct Hdf5SpectraReader {
    path: String,
    spectrum_dataset_name: String,
    precursor_dataset_name: String,
    _file: File,
    spectrum: Dataset,
    precursor: Dataset,
    length: usize,
    channels: usize,
    peaks: usize,
    spectrum_chunk: Option<Vec<usize>>,
    precursor_chunk: Option<Vec<usize>>,
}

#[pymethods]
impl Hdf5SpectraReader {
    #[new]
    #[pyo3(signature = (path, spectrum_dataset="spectrum", precursor_dataset="precursor_mz"))]
    fn new(path: String, spectrum_dataset: &str, precursor_dataset: &str) -> PyResult<Self> {
        let file = File::open(&path).map_err(to_py_runtime_error)?;
        let spectrum = file
            .dataset(spectrum_dataset)
            .map_err(to_py_runtime_error)?;
        let precursor = file
            .dataset(precursor_dataset)
            .map_err(to_py_runtime_error)?;

        let spectrum_shape = spectrum.shape();
        let (length, channels, peaks) = validate_spectrum_shape(&spectrum_shape, spectrum_dataset)?;
        validate_precursor_shape(&precursor.shape(), length, precursor_dataset)?;
        let spectrum_chunk = spectrum.chunk();
        let precursor_chunk = precursor.chunk();

        Ok(Self {
            path,
            spectrum_dataset_name: spectrum_dataset.to_string(),
            precursor_dataset_name: precursor_dataset.to_string(),
            _file: file,
            spectrum,
            precursor,
            length,
            channels,
            peaks,
            spectrum_chunk,
            precursor_chunk,
        })
    }

    fn __len__(&self) -> usize {
        self.length
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn spectrum_dataset(&self) -> &str {
        &self.spectrum_dataset_name
    }

    #[getter]
    fn precursor_dataset(&self) -> &str {
        &self.precursor_dataset_name
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.length, self.channels, self.peaks)
    }

    #[getter]
    fn chunk_rows(&self) -> usize {
        self.spectrum_chunk
            .as_ref()
            .and_then(|chunk| chunk.first().copied())
            .unwrap_or(1)
            .max(1)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("path", &self.path)?;
        info.set_item("spectrum_dataset", &self.spectrum_dataset_name)?;
        info.set_item("precursor_dataset", &self.precursor_dataset_name)?;
        info.set_item("length", self.length)?;
        info.set_item("channels", self.channels)?;
        info.set_item("peaks", self.peaks)?;
        info.set_item("shape", (self.length, self.channels, self.peaks))?;
        info.set_item("spectrum_chunk", self.spectrum_chunk.clone())?;
        info.set_item("precursor_chunk", self.precursor_chunk.clone())?;
        Ok(info)
    }

    #[pyo3(signature = (index))]
    fn read_row<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        self.read_batch(py, vec![index], true, true)
    }

    #[pyo3(signature = (indices, sort_reads=true, use_rayon=true))]
    fn read_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        sort_reads: bool,
        use_rayon: bool,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        let batch_len = indices.len();
        let row_width = self
            .channels
            .checked_mul(self.peaks)
            .ok_or_else(|| PyValueError::new_err("spectrum row is too large"))?;
        let total_width = batch_len
            .checked_mul(row_width)
            .ok_or_else(|| PyValueError::new_err("requested batch is too large"))?;

        for &index in &indices {
            if index >= self.length {
                return Err(PyIndexError::new_err(format!(
                    "index {index} out of range for length {}",
                    self.length
                )));
            }
        }

        let mut spectra_out = vec![0.0f32; total_width];
        let mut precursor_out = vec![0.0f32; batch_len];
        if batch_len == 0 {
            let spectra = spectra_out
                .into_pyarray(py)
                .reshape([0, self.channels, self.peaks])?;
            let precursor = precursor_out.into_pyarray(py);
            return Ok((spectra, precursor));
        }

        let mut pairs: Vec<(usize, usize)> = indices.into_iter().enumerate().collect();
        if sort_reads {
            pairs.sort_unstable_by_key(|&(_, index)| index);
        }

        for (pair_start, row_start, row_end) in contiguous_runs(&pairs) {
            let run_len = row_end - row_start;
            let pair_end = pair_start + run_len;

            let spectra: Array3<f64> = self
                .spectrum
                .read_slice(s![row_start..row_end, .., ..])
                .map_err(to_py_runtime_error)?;
            let precursor: Array1<f32> = self
                .precursor
                .read_slice(s![row_start..row_end])
                .map_err(to_py_runtime_error)?;

            let spectra_slice = spectra.as_slice_memory_order().ok_or_else(|| {
                PyRuntimeError::new_err("HDF5 spectrum slice was not contiguous in memory order")
            })?;
            let precursor_slice = precursor.as_slice_memory_order().ok_or_else(|| {
                PyRuntimeError::new_err("HDF5 precursor slice was not contiguous in memory order")
            })?;

            if use_rayon && spectra_slice.len() >= 4096 {
                let mut converted = vec![0.0f32; spectra_slice.len()];
                converted
                    .par_iter_mut()
                    .zip(spectra_slice.par_iter())
                    .for_each(|(dst, src)| *dst = *src as f32);
                for (local_pos, &(original_pos, _)) in
                    pairs[pair_start..pair_end].iter().enumerate()
                {
                    let src_start = local_pos * row_width;
                    let dst_start = original_pos * row_width;
                    spectra_out[dst_start..dst_start + row_width]
                        .copy_from_slice(&converted[src_start..src_start + row_width]);
                    precursor_out[original_pos] = precursor_slice[local_pos];
                }
            } else {
                for (local_pos, &(original_pos, _)) in
                    pairs[pair_start..pair_end].iter().enumerate()
                {
                    let src_start = local_pos * row_width;
                    let dst_start = original_pos * row_width;
                    for offset in 0..row_width {
                        spectra_out[dst_start + offset] = spectra_slice[src_start + offset] as f32;
                    }
                    precursor_out[original_pos] = precursor_slice[local_pos];
                }
            }
        }

        let spectra =
            spectra_out
                .into_pyarray(py)
                .reshape([batch_len, self.channels, self.peaks])?;
        let precursor = precursor_out.into_pyarray(py);
        Ok((spectra, precursor))
    }
}

#[pyfunction]
#[pyo3(signature = (
    input_path,
    output_dir,
    samples_per_shard,
    total_samples,
    num_shards,
    spectrum_dataset,
    precursor_dataset,
    stratify_dataset,
    stratum_upper_edges,
    block_rows,
    seed,
    shard_prefix,
    compression,
    gzip_level,
    overwrite,
    progress_interval_seconds
))]
#[allow(clippy::too_many_arguments)]
fn shard_hdf5_stratified(
    input_path: String,
    output_dir: String,
    samples_per_shard: usize,
    total_samples: Option<usize>,
    num_shards: Option<usize>,
    spectrum_dataset: &str,
    precursor_dataset: &str,
    stratify_dataset: Option<String>,
    stratum_upper_edges: Vec<f64>,
    block_rows: usize,
    seed: u64,
    shard_prefix: &str,
    compression: &str,
    gzip_level: u8,
    overwrite: bool,
    progress_interval_seconds: Option<f64>,
) -> PyResult<String> {
    if block_rows == 0 {
        return Err(PyValueError::new_err("block_rows must be positive"));
    }
    validate_stratum_edges(&stratum_upper_edges)?;
    if gzip_level > 9 {
        return Err(PyValueError::new_err("gzip_level must be between 0 and 9"));
    }
    let use_deflate = match compression {
        "none" => false,
        "gzip" | "source" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported compression {other:?}; use one of: source, none, gzip"
            )))
        }
    };

    let output_path = Path::new(&output_dir);
    fs::create_dir_all(output_path).map_err(to_py_runtime_error)?;

    let source_file = File::open(&input_path).map_err(to_py_runtime_error)?;
    let spectrum = source_file
        .dataset(spectrum_dataset)
        .map_err(to_py_runtime_error)?;
    let precursor = source_file
        .dataset(precursor_dataset)
        .map_err(to_py_runtime_error)?;
    let spectrum_shape = spectrum.shape();
    let (rows, channels, peaks) = validate_spectrum_shape(&spectrum_shape, spectrum_dataset)?;
    if rows == 0 {
        return Err(PyValueError::new_err("source spectrum dataset is empty"));
    }
    validate_precursor_shape(&precursor.shape(), rows, precursor_dataset)?;

    let stratify_dataset_name = stratify_dataset
        .as_deref()
        .unwrap_or(precursor_dataset)
        .to_string();
    let stratum_values = source_file
        .dataset(&stratify_dataset_name)
        .map_err(to_py_runtime_error)?;
    validate_precursor_shape(&stratum_values.shape(), rows, &stratify_dataset_name)?;

    let shard_sizes = shard_sizes_from_request(rows, samples_per_shard, total_samples, num_shards)?;
    let selected_total = shard_sizes
        .iter()
        .try_fold(0usize, |acc, value| acc.checked_add(*value))
        .ok_or_else(|| PyValueError::new_err("selected sample count overflowed"))?;
    let stratum_count = stratum_upper_edges.len() + 1;
    let progress_interval = progress_interval_seconds.and_then(|seconds| {
        if seconds <= 0.0 {
            None
        } else {
            Some(Duration::from_secs_f64(seconds))
        }
    });

    let source_spectrum_chunk = spectrum
        .chunk()
        .unwrap_or_else(|| vec![block_rows.min(rows), channels, peaks]);
    let source_chunk_rows = source_spectrum_chunk
        .first()
        .copied()
        .unwrap_or(block_rows)
        .max(1);
    let planning_block_rows = (block_rows / source_chunk_rows).max(1) * source_chunk_rows;

    let mut stratum_counts = vec![0usize; stratum_count];
    let mut chunks_by_stratum = vec![Vec::<usize>::new(); stratum_count];
    let mut last_count_report = Instant::now();
    for start in (0..rows).step_by(planning_block_rows) {
        let stop = (start + planning_block_rows).min(rows);
        let values: Array1<f64> = stratum_values
            .read_slice(s![start..stop])
            .map_err(to_py_runtime_error)?;
        let values_slice = values.as_slice_memory_order().ok_or_else(|| {
            PyRuntimeError::new_err("HDF5 stratum slice was not contiguous in memory order")
        })?;
        for chunk_start in (start..stop).step_by(source_chunk_rows) {
            let chunk_stop = (chunk_start + source_chunk_rows).min(rows);
            let local_start = chunk_start - start;
            let local_stop = chunk_stop - start;
            let mut chunk_hist = vec![0usize; stratum_count];
            for &value in &values_slice[local_start..local_stop] {
                let stratum = stratum_for_value(value, &stratum_upper_edges);
                stratum_counts[stratum] += 1;
                chunk_hist[stratum] += 1;
            }
            let chunk_key = chunk_hist
                .iter()
                .enumerate()
                .max_by_key(|&(_, count)| count)
                .map(|(index, _)| index)
                .unwrap_or(0);
            chunks_by_stratum[chunk_key].push(chunk_start);
        }
        report_progress(
            "plan-chunks",
            stop,
            rows,
            &mut last_count_report,
            progress_interval,
        );
    }
    report_progress(
        "plan-chunks",
        rows,
        rows,
        &mut last_count_report,
        progress_interval,
    );

    let selected_chunk_count = selected_total.div_ceil(source_chunk_rows);
    let available_chunks_by_stratum: Vec<usize> = chunks_by_stratum
        .iter()
        .map(|chunks| chunks.len())
        .collect();
    let selected_chunks_by_stratum =
        largest_remainder_allocation(&available_chunks_by_stratum, selected_chunk_count)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut selected_chunk_starts = Vec::with_capacity(selected_chunk_count);
    for (chunks, &target_count) in chunks_by_stratum
        .iter_mut()
        .zip(selected_chunks_by_stratum.iter())
    {
        chunks.shuffle(&mut rng);
        selected_chunk_starts.extend_from_slice(&chunks[..target_count]);
    }
    let mut selected_set: HashSet<usize> = selected_chunk_starts.iter().copied().collect();
    selected_chunk_starts.sort_unstable();

    let mut selected_chunks = Vec::<(usize, usize)>::with_capacity(selected_chunk_starts.len());
    let mut remaining_selected_rows = selected_total;
    for &chunk_start in &selected_chunk_starts {
        if remaining_selected_rows == 0 {
            break;
        }
        let chunk_len = (rows - chunk_start).min(source_chunk_rows);
        let take_rows = chunk_len.min(remaining_selected_rows);
        selected_chunks.push((chunk_start, take_rows));
        remaining_selected_rows -= take_rows;
    }
    if remaining_selected_rows > 0 {
        for chunk_start in (0..rows).step_by(source_chunk_rows) {
            if remaining_selected_rows == 0 {
                break;
            }
            if !selected_set.insert(chunk_start) {
                continue;
            }
            let chunk_len = (rows - chunk_start).min(source_chunk_rows);
            let take_rows = chunk_len.min(remaining_selected_rows);
            selected_chunks.push((chunk_start, take_rows));
            remaining_selected_rows -= take_rows;
        }
        selected_chunks.sort_unstable_by_key(|&(chunk_start, _)| chunk_start);
    }
    if remaining_selected_rows != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "selected chunk plan is short by {remaining_selected_rows} rows"
        )));
    }
    let selected_source_chunk_count = selected_chunks.len();

    let manifest_path = output_path.join(MANIFEST_NAME);
    let shard_paths: Vec<PathBuf> = (0..shard_sizes.len())
        .map(|shard_id| output_path.join(format!("{shard_prefix}_{shard_id:05}.hdf5")))
        .collect();
    let existing: Vec<PathBuf> = std::iter::once(manifest_path.clone())
        .chain(shard_paths.iter().cloned())
        .filter(|path| path.exists())
        .collect();
    if !existing.is_empty() && !overwrite {
        let preview = existing
            .iter()
            .take(5)
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(PyRuntimeError::new_err(format!(
            "refusing to overwrite existing shard outputs: {preview}"
        )));
    }
    if overwrite {
        for path in existing {
            fs::remove_file(path).map_err(to_py_runtime_error)?;
        }
    }

    let mut all_dataset_names = Vec::new();
    visit_datasets(&source_file, "", &mut all_dataset_names).map_err(to_py_runtime_error)?;
    all_dataset_names.sort();
    let mut row_dataset_names = Vec::new();
    let mut static_dataset_names = Vec::new();
    for dataset_name in &all_dataset_names {
        let dataset = source_file
            .dataset(dataset_name)
            .map_err(to_py_runtime_error)?;
        let shape = dataset.shape();
        if shape.first().copied() == Some(rows) {
            row_dataset_names.push(dataset_name.clone());
        } else {
            static_dataset_names.push(dataset_name.clone());
        }
    }

    struct ShardWriter {
        _file: File,
        datasets: HashMap<String, Dataset>,
    }

    let mut writers = Vec::with_capacity(shard_sizes.len());
    for (&shard_size, shard_path) in shard_sizes.iter().zip(shard_paths.iter()) {
        let out_file = File::create(shard_path).map_err(to_py_runtime_error)?;
        let mut output_datasets = HashMap::new();

        for dataset_name in &row_dataset_names {
            let source_dataset = source_file
                .dataset(dataset_name)
                .map_err(to_py_runtime_error)?;
            let type_desc = source_dataset
                .dtype()
                .and_then(|dtype| dtype.to_descriptor())
                .map_err(to_py_runtime_error)?;
            let mut output_shape = source_dataset.shape();
            output_shape[0] = shard_size;
            let source_chunk = source_dataset.chunk().unwrap_or_else(|| {
                let mut chunk = output_shape.clone();
                chunk[0] = source_chunk_rows.min(shard_size.max(1));
                chunk
            });
            let output_chunk = bounded_chunk_dynamic(&source_chunk, &output_shape);
            let output_dataset = create_dataset_like(
                &out_file,
                dataset_name,
                &type_desc,
                &output_shape,
                &output_chunk,
                use_deflate,
                gzip_level,
            )?;
            output_datasets.insert(dataset_name.clone(), output_dataset);
        }

        for dataset_name in &static_dataset_names {
            let source_dataset = source_file
                .dataset(dataset_name)
                .map_err(to_py_runtime_error)?;
            let type_desc = source_dataset
                .dtype()
                .and_then(|dtype| dtype.to_descriptor())
                .map_err(to_py_runtime_error)?;
            let output_shape = source_dataset.shape();
            let source_chunk = source_dataset
                .chunk()
                .unwrap_or_else(|| output_shape.iter().map(|dim| (*dim).max(1)).collect());
            let output_chunk = bounded_chunk_dynamic(&source_chunk, &output_shape);
            let output_dataset = create_dataset_like(
                &out_file,
                dataset_name,
                &type_desc,
                &output_shape,
                &output_chunk,
                use_deflate,
                gzip_level,
            )?;
            output_datasets.insert(dataset_name.clone(), output_dataset);
        }

        writers.push(ShardWriter {
            _file: out_file,
            datasets: output_datasets,
        });
    }

    let shard_stratum_counts = count_selected_strata(
        &precursor,
        &selected_chunks,
        &shard_sizes,
        &stratum_upper_edges,
    )?;

    for dataset_name in &static_dataset_names {
        let source_dataset = source_file
            .dataset(dataset_name)
            .map_err(to_py_runtime_error)?;
        let outputs: Vec<Dataset> = writers
            .iter()
            .map(|writer| {
                writer
                    .datasets
                    .get(dataset_name)
                    .expect("static output dataset was created")
                    .clone()
            })
            .collect();
        copy_static_dataset(&source_dataset, &outputs, dataset_name)?;
    }

    for dataset_name in &row_dataset_names {
        let source_dataset = source_file
            .dataset(dataset_name)
            .map_err(to_py_runtime_error)?;
        let outputs: Vec<Dataset> = writers
            .iter()
            .map(|writer| {
                writer
                    .datasets
                    .get(dataset_name)
                    .expect("row-aligned output dataset was created")
                    .clone()
            })
            .collect();
        copy_selected_dataset(
            dataset_name,
            &source_dataset,
            &outputs,
            &selected_chunks,
            &shard_sizes,
            channels,
            peaks,
            progress_interval,
        )?;
    }
    let created_unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(to_py_runtime_error)?
        .as_secs_f64();
    let shards_json: Vec<_> = shard_paths
        .iter()
        .zip(shard_sizes.iter())
        .zip(shard_stratum_counts.iter())
        .map(|((path, rows), stratum_counts)| {
            json!({
                "path": path.file_name().and_then(|name| name.to_str()).unwrap_or_default(),
                "rows": rows,
                "stratum_counts": stratum_counts,
            })
        })
        .collect();
    let manifest = json!({
        "format": "fdataloader.shards.v1",
        "created_unix_seconds": created_unix_seconds,
        "source_path": input_path,
        "resolved_source_path": input_path,
        "spectrum_dataset": spectrum_dataset,
        "precursor_dataset": precursor_dataset,
        "stratify_dataset": stratify_dataset_name,
        "stratum_upper_edges": stratum_upper_edges,
        "source_rows": rows,
        "samples_per_shard": samples_per_shard,
        "total_samples": total_samples,
        "selected_rows": selected_total,
        "shard_rows": shard_sizes,
        "seed": seed,
        "implementation": "rust",
        "sampling_unit": "source_chunk",
        "source_chunk_rows": source_chunk_rows,
        "selected_source_chunks": selected_source_chunk_count,
        "source_stratum_counts": stratum_counts,
        "selected_chunks_by_stratum": selected_chunks_by_stratum,
        "row_aligned_datasets": row_dataset_names,
        "static_datasets": static_dataset_names,
        "compression": compression,
        "gzip_level": if use_deflate { Some(gzip_level) } else { None },
        "shards": shards_json,
    });
    let manifest_text = serde_json::to_string_pretty(&manifest).map_err(to_py_runtime_error)?;
    fs::write(&manifest_path, format!("{manifest_text}\n")).map_err(to_py_runtime_error)?;
    Ok(manifest_text)
}

#[pyfunction]
#[pyo3(signature = (path, spectrum_dataset="spectrum", precursor_dataset="precursor_mz"))]
fn inspect_file<'py>(
    py: Python<'py>,
    path: String,
    spectrum_dataset: &str,
    precursor_dataset: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let reader = Hdf5SpectraReader::new(path, spectrum_dataset, precursor_dataset)?;
    reader.info(py)
}

fn visit_datasets(group: &hdf5::Group, prefix: &str, out: &mut Vec<String>) -> hdf5::Result<()> {
    for name in group.member_names()? {
        let full_name = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        if group.dataset(&name).is_ok() {
            out.push(full_name);
        } else if let Ok(child) = group.group(&name) {
            visit_datasets(&child, &full_name, out)?;
        }
    }
    Ok(())
}

#[pyfunction]
fn list_datasets<'py>(py: Python<'py>, path: String) -> PyResult<Bound<'py, PyList>> {
    let file = File::open(&path).map_err(to_py_runtime_error)?;
    let mut names = Vec::new();
    visit_datasets(&file, "", &mut names).map_err(to_py_runtime_error)?;
    names.sort();
    Ok(PyList::new(py, names)?)
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Hdf5SpectraReader>()?;
    m.add_function(wrap_pyfunction!(inspect_file, m)?)?;
    m.add_function(wrap_pyfunction!(list_datasets, m)?)?;
    m.add_function(wrap_pyfunction!(shard_hdf5_stratified, m)?)?;
    Ok(())
}
