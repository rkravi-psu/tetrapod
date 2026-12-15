import warnings
import numpy as np
import scipy.ndimage as ndi
import scipy.optimize as spo
from scipy.spatial import cKDTree
from skimage.feature import blob_log
import pandas as pd



try:
    from tqdm.auto import tqdm
except ImportError:  # progress bar is optional
    tqdm = None



def gaussian_2d_rotated(xy, x0, y0, theta_deg, sigma_x, sigma_y, amp, offset=0.0):
    """
    Rotated elliptical 2D Gaussian on an optional constant background.

        f(x, y) = amp * exp(-0.5 * ((xr / sigma_x)**2 + (yr / sigma_y)**2)) + offset
        xr =  (x - x0) cos(theta) + (y - y0) sin(theta)
        yr = -(x - x0) sin(theta) + (y - y0) cos(theta)

    The rotation lets the ellipse point in any direction, not only along
    the pixel axes. Atom columns are often elongated by drift, scan
    distortion, astigmatism, tilt or unresolved neighbours.

    Parameters
    ----------
    xy : tuple of arrays (x, y)
        Pixel coordinates, x = column index, y = row index. Same shape.
    x0, y0 : float
        Centre of the Gaussian (column, row) in pixels. Can be sub-pixel.
    theta_deg : float
        Rotation of the Gaussian's own axes from the image x axis, in
        degrees (appears clockwise in imshow, since rows increase downward).
    sigma_x, sigma_y : float
        Standard deviations (px) along the ROTATED axes, not the image axes.
        FWHM = 2.355 * sigma.
    amp : float
        Peak height at (x0, y0). Not normalised: the integrated intensity
        (volume) is 2 * pi * amp * sigma_x * sigma_y.
    offset : float, optional
        Constant background level (default 0 = no background). curve_fit
        fits it only when p0 has 7 values; with 6 it stays 0.

    Returns
    -------
    ndarray, same shape as x and y : model intensity at each coordinate.
    """
    x, y = xy
    theta = np.deg2rad(theta_deg)

    # shift to the Gaussian's centre
    xp = x - x0
    yp = y - y0

    # rotate into the Gaussian's own (principal-axis) frame
    xr = xp * np.cos(theta) + yp * np.sin(theta)
    yr = -xp * np.sin(theta) + yp * np.cos(theta)

    expo = -0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2)
    return amp * np.exp(expo) + offset


def initialize_gauss2D(x, y, z):
    """
    Moment-based initial guess for gaussian_2d_rotated.

    Each pixel is weighted by w = z - min(z) (darkest pixel = 0 weight,
    a crude background removal). The centre is the weighted centroid and
    the sigmas are the weighted standard deviations along the image x and
    y axes. The rotation is not estimated (theta = 0); curve_fit finds it.

    Parameters
    ----------
    x, y : array_like
        Pixel column and row coordinates (any shape, flattened).
    z : array_like
        Intensities at (x, y); same size as x and y.

    Returns
    -------
    ndarray, shape (6,)
        [x0, y0, theta_deg, sigma_x, sigma_y, amp], in the argument order
        of gaussian_2d_rotated, so it can be used directly as p0.
          x0, y0           : weighted centroid (px)
          theta_deg        : always 0.0
          sigma_x, sigma_y : weighted std along the image x / y axes (px)
          amp              : max(z)
 
    """
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    z = np.asarray(z).ravel()

    # weights: intensity above the window minimum
    zmin = np.min(z)
    w = z - zmin
    wsum = np.sum(w)

    # flat window -> no peak to measure, return a safe default
    if wsum <= 1e-12:
        return np.array([
            np.mean(x),
            np.mean(y),
            0.0,
            max(np.std(x), 1.0),
            max(np.std(y), 1.0),
            np.max(z)
        ])

    # first moments: intensity-weighted centre of mass
    x0 = np.sum(x * w) / wsum
    y0 = np.sum(y * w) / wsum

    dx = x - x0
    dy = y - y0

    # second moments: weighted spread along the image axes
    sigma_x = np.sqrt(np.sum((dx ** 2) * w) / wsum)
    sigma_y = np.sqrt(np.sum((dy ** 2) * w) / wsum)

    amp = np.max(z)

    return np.array([x0, y0, 0.0, sigma_x, sigma_y, amp])


def nearest_neighbor_distances(peaks):
    """
    Distance from each peak to its nearest *other* peak.

    Parameters
    ----------
    peaks : (N, >=2) array of (y, x, ...)

    Returns
    -------
    dist : (N,) array of distances in pixels. Peaks with no other peak at
        a non-zero distance (a single peak, or only exact duplicates) get
        NaN instead of crashing.
    """
    pos = np.asarray(peaks, dtype=np.float64)[:, 0:2]
    dist = np.full(len(pos), np.nan)
    if len(pos) < 2:
        return dist
    # query up to 8 neighbours; the first is the peak itself (distance 0)
    tree = cKDTree(pos)
    k = min(len(pos), 8)
    d, _ = tree.query(pos, k=k)
    d = np.where(d > 0, d, np.inf)  # ignore self and exact duplicates
    nearest = d.min(axis=1)
    ok = np.isfinite(nearest)
    dist[ok] = nearest[ok]
    # rare case: many exact duplicates hide the true neighbour -> brute force
    for ii in np.where(~ok)[0]:
        d2 = np.sum((pos - pos[ii]) ** 2, axis=1)
        d2 = d2[d2 > 0]
        if d2.size:
            dist[ii] = np.sqrt(d2.min())
    return dist


def median_spacing(peaks, med_dist=None):
    """
    Typical column spacing, used as the fit-window half-size in mpfit.

    Parameters
    ----------
    peaks : (N, >=2) array of (y, x, ...)
    med_dist : float or None
        If given, returned as is (manual override).

    Returns
    -------
    float : median nearest-neighbour distance in pixels.

    Raises
    ------
    ValueError if there are fewer than two distinct peaks and no override.
    """
    if med_dist is not None:
        return float(med_dist)
    dist = nearest_neighbor_distances(peaks)
    if np.all(np.isnan(dist)):
        raise ValueError(
            "Cannot estimate the peak spacing: fewer than two distinct peaks. "
            "Pass med_dist= (window half-size in pixels) explicitly."
        )
    return float(np.nanmedian(dist))


def _progress(iterable, show, desc):
    """Wrap `iterable` in a tqdm progress bar if requested and available."""
    if show and tqdm is not None:
        return tqdm(iterable, desc=desc)
    return iterable


def _normalize(image):
    """Return `image` as float64 rescaled to 0..1 (NaNs ignored for min/max)."""
    img = np.asarray(image, dtype=np.float64)
    lo, hi = np.nanmin(img), np.nanmax(img)
    return (img - lo) / max(hi - lo, 1e-12)



def find_peaks_blob(
    image,
    min_sigma=1.0,
    max_sigma=5.0,
    num_sigma=10,
    threshold=0.05,
    overlap=0.5,
    log_scale=False,
    exclude_border=False,
    normalize=True,
    threshold_rel=None,
):
    """
    Initial atomic-column positions with skimage.feature.blob_log
    (Laplacian of Gaussian blob detection).

    Parameters
    ----------
    image : 2D array
    min_sigma, max_sigma : float
        Smallest / largest blob sigma (px) searched. Roughly the column
        radius / sqrt(2).
    num_sigma : int
        Number of sigma values tried between min_sigma and max_sigma.
    threshold : float
        Minimum LoG response. With normalize=True this is relative to the
        0..1 image range. Lower = more (and weaker) detections.
    overlap : float
        If two blobs overlap by more than this fraction, the smaller is
        removed.
    log_scale : bool
        Space the sigma values logarithmically instead of linearly.
    exclude_border : bool or int
        Ignore detections this close to the image edge.
    normalize : bool
        Rescale the image to 0..1 first.
    threshold_rel : float or None
        Optional threshold relative to the maximum LoG response
        (newer skimage only); passed through if given.

    Returns
    -------
    blobs : (N, 3) array of (y, x, sigma), exactly as blob_log returns it.
        Positions are whole pixels; the blob radius is ~ sqrt(2) * sigma.
    """

    img = _normalize(image) if normalize else np.asarray(image, dtype=np.float64)
    kwargs = dict(
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold=threshold,
        overlap=overlap,
        log_scale=log_scale,
        exclude_border=exclude_border,
    )
    if threshold_rel is not None:
        kwargs["threshold_rel"] = threshold_rel
    blobs = np.asarray(blob_log(img, **kwargs), dtype=np.float64)
    if blobs.size == 0:
        return np.zeros((0, 3))
    return blobs[:, :3]


def find_peaks_com(
    image,
    threshold="otsu",
    smooth_sigma=1.0,
    min_area=4,
    max_area=None,
    background="min",
    exclude_border=0,
):
    """
    Initial atomic-column positions by thresholding and center of mass.

    The (optionally smoothed) image is thresholded, connected bright
    regions are labelled, and each region's intensity-weighted center of
    mass is computed on the *unsmoothed* image.

    Parameters
    ----------
    image : 2D array
    threshold : "otsu" or float
        "otsu" = skimage Otsu threshold on the smoothed, normalized image.
        A float in 0..1 is a fraction of the normalized image range.
    smooth_sigma : float
        Gaussian smoothing (px) used only to build the mask. 0 = none.
    min_area, max_area : int
        Regions outside this pixel-area range are dropped (noise specks /
        merged columns).
    background : "min", "none" or float
        Subtracted before weighting. "min" = minimum inside each region.
    exclude_border : int
        Drop columns whose center is closer than this to the image edge.

    Returns
    -------
    blobs : (N, 3) array of (y, x, sigma), same layout as blob_log.
        Positions are sub-pixel. sigma is an equivalent size:
        sqrt(area / pi) / sqrt(2), so that sqrt(2) * sigma is the radius
        of a disk with the region's area.

    Notes
    -----
    Columns that touch at the threshold level merge into one region. Raise
    the threshold, lower smooth_sigma, set max_area, or curate by hand.
    """
    img = np.asarray(image, dtype=np.float64)
    norm = _normalize(img)
    # smoothing only for the mask, so noise does not split columns
    sm = ndi.gaussian_filter(norm, smooth_sigma) if smooth_sigma and smooth_sigma > 0 else norm

    if isinstance(threshold, str):
        if threshold.lower() != "otsu":
            raise ValueError("threshold must be 'otsu' or a float")
        from skimage.filters import threshold_otsu
        thr = threshold_otsu(sm)
    else:
        thr = float(threshold)

    # label connected bright regions: labels = 0 background, 1..n regions
    labels, n = ndi.label(sm > thr)
    if n == 0:
        return np.zeros((0, 3))

    idx = np.arange(1, n + 1)
    areas = np.asarray(ndi.sum(np.ones_like(norm), labels, idx), dtype=np.float64)

    # weights for the center of mass (background removed, clipped at 0)
    if background == "min":
        bg = np.asarray(ndi.minimum(norm, labels, idx), dtype=np.float64)
        weights = norm - np.concatenate([[0.0], bg])[labels]
    elif background == "none" or background is None:
        weights = norm.copy()
    else:
        weights = norm - float(background)
    weights = np.clip(weights, 0, None)
    weights[labels == 0] = 0

    com = np.array(ndi.center_of_mass(weights, labels, idx), dtype=np.float64)
    if com.ndim == 1:
        com = com[None, :]

    # filter by area, finite result and distance to the border
    keep = areas >= min_area
    if max_area is not None:
        keep &= areas <= max_area
    keep &= np.all(np.isfinite(com), axis=1)
    if exclude_border:
        b = exclude_border
        keep &= (com[:, 0] >= b) & (com[:, 0] <= img.shape[0] - 1 - b)
        keep &= (com[:, 1] >= b) & (com[:, 1] <= img.shape[1] - 1 - b)

    sig = np.sqrt(areas / np.pi) / np.sqrt(2)
    return np.column_stack([com[keep], sig[keep]])


def find_initial_peaks(image, method="blob", **kwargs):
    """
    Initial atomic-column positions (dispatcher).

    Parameters
    ----------
    image : 2D array
    method : str
        "blob" (or "log", "blob_log") -> find_peaks_blob
        "com"  (or "center_of_mass")  -> find_peaks_com
    **kwargs : passed to the chosen function.

    Returns
    -------
    blobs : (N, 3) array of (y, x, sigma).
    """
    method = method.lower()
    if method in ("blob", "log", "blob_log"):
        return find_peaks_blob(image, **kwargs)
    if method in ("com", "center_of_mass"):
        return find_peaks_com(image, **kwargs)
    raise ValueError("method must be 'blob' or 'com'")



class curate_blobs:
    """
    Interactive removal / addition of blob candidates in Jupyter.

    Usage
    -----
        %matplotlib widget
        curator = curate_blobs(deconv, blobs)
        # click to remove; switch to Add and click missed atoms;
        # press "Save blobs", then in the next cell:
        blobs = curator.blobs            # curated (N, 3) array
        curator.summary                  # original / curated / counts

    Parameters
    ----------
    image : 2D array shown and used to snap added points.
    blobs : (N, >=2) array of (y, x, ...).
    remove_radius_px : initial click tolerance for removal.
    add_refine_radius_px : added points snap to the brightest pixel within
        this radius (0 = no snapping).
    default_sigma : sigma for added rows if no existing sigma is available
        (e.g. atom_size_nm / pixel_size_nm).
    figsize : matplotlib figure size.
    cmap : colormap for the image.

    Attributes
    ----------
    original : the blobs passed in (unchanged).
    curated  : the current, edited blobs.
    history  : list of previous `curated` arrays (for Undo).
    saved    : array stored by "Save blobs", or None.
    """

    def __init__(self, image, blobs, remove_radius_px=8.0,
                 add_refine_radius_px=6, default_sigma=1.0, figsize=(9, 9),
                 cmap="gray"):
        """Build the widgets and the figure, and display them."""
        import matplotlib.pyplot as plt
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise ImportError(
                "Manual curation needs ipywidgets. Install/enable ipywidgets, "
                "or edit `blobs` as a NumPy array."
            ) from exc

        self.image = np.asarray(image)
        self.original = np.asarray(blobs, dtype=float).copy()
        if self.original.ndim != 2 or self.original.shape[1] < 2:
            raise ValueError("Expected `blobs` with at least y and x columns.")
        self.curated = self.original.copy()
        self.history = []
        self.default_sigma = float(default_sigma)
        self.saved = None

        # controls
        w = widgets
        self.mode = w.ToggleButtons(options=[("Remove", "remove"), ("Add", "add")],
                                    value="remove", description="Mode:")
        self.radius_slider = w.FloatSlider(value=remove_radius_px, min=1.0, max=30.0,
                                           step=0.5, description="Remove px:",
                                           continuous_update=False)
        self.refine_slider = w.IntSlider(value=add_refine_radius_px, min=0, max=25,
                                         step=1, description="Add refine:",
                                         continuous_update=False)
        undo_button = w.Button(description="Undo")
        reset_button = w.Button(description="Reset")
        save_button = w.Button(description="Save blobs", button_style="success")
        self.status = w.HTML()

        # image with the candidates as red circles (scatter takes x, y)
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.imshow(self.image, cmap=cmap)
        self.scatter = self.ax.scatter(self.curated[:, 1], self.curated[:, 0], s=18,
                                       facecolors="none", edgecolors="red",
                                       linewidths=0.8, alpha=0.8)
        self.ax.set_title("Manual blob candidate curation")
        self.ax.set_axis_off()

        # callbacks
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        undo_button.on_click(self._undo)
        reset_button.on_click(self._reset)
        save_button.on_click(self._save)
        self.mode.observe(lambda _change: self._set_status(), names="value")

        controls = w.HBox([self.mode, self.radius_slider, self.refine_slider,
                           undo_button, reset_button, save_button])
        display(w.VBox([controls, self.status]))
        self._set_status("Click a candidate to remove it, or switch to Add and click a missed atom.")

    # --- results -------------------------------------------------------
    @property
    def blobs(self):
        """Last saved curated array (current state if never saved)."""
        return (self.saved if self.saved is not None else self.curated).copy()

    @property
    def summary(self):
        """Dict with the original and curated arrays and their lengths."""
        cur = self.blobs
        return {
            "original_blobs": self.original.copy(),
            "curated_blobs": cur,
            "n_original": len(self.original),
            "n_curated": len(cur),
        }

    # --- internals -----------------------------------------------------
    def _nearest_local_maximum(self, yx, radius):
        """
        Snap an added candidate to the brightest nearby pixel.

        yx : clicked (y, x). radius : search half-size in px (0 = no snap).
        Returns the (y, x) of the brightest pixel in the square window.
        """
        y, x = yx
        radius = int(radius)
        if radius <= 0:
            return np.array([y, x], dtype=float)
        img = self.image
        y0 = max(0, int(round(y)) - radius)
        y1 = min(img.shape[0], int(round(y)) + radius + 1)
        x0 = max(0, int(round(x)) - radius)
        x1 = min(img.shape[1], int(round(x)) + radius + 1)
        patch = np.asarray(img[y0:y1, x0:x1], dtype=float)
        if patch.size == 0 or not np.any(np.isfinite(patch)):
            return np.array([y, x], dtype=float)
        ly, lx = np.unravel_index(np.nanargmax(patch), patch.shape)
        return np.array([y0 + ly, x0 + lx], dtype=float)

    def _new_row(self, yx):
        """
        Row compatible with blob_log output for a newly added point.

        Extra columns (sigma) get the median sigma of the existing
        candidates, or default_sigma if there is none.
        """
        row = np.full(self.original.shape[1], np.nan, dtype=float)
        row[:2] = yx
        if row.size > 2:
            src = self.curated if len(self.curated) else self.original
            s = np.nanmedian(src[:, 2]) if len(src) else np.nan
            row[2:] = s if np.isfinite(s) else self.default_sigma
        return row

    def _set_status(self, message=""):
        """Update the status line (count, mode and a message)."""
        self.status.value = (f"<b>{len(self.curated)}</b> blob candidates | "
                             f"mode: <b>{self.mode.value}</b> | {message}")

    def _redraw(self, message=""):
        """Redraw the candidate markers and the status line."""
        if len(self.curated):
            self.scatter.set_offsets(self.curated[:, [1, 0]])
        else:
            self.scatter.set_offsets(np.empty((0, 2)))
        self._set_status(message)
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        """
        Mouse click: in Remove mode delete the nearest candidate (if within
        the remove radius); in Add mode add a snapped candidate.
        """
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        click = np.array([event.ydata, event.xdata], dtype=float)

        if self.mode.value == "remove":
            if len(self.curated) == 0:
                self._redraw("No candidates left to remove.")
                return
            d, idx = cKDTree(self.curated[:, :2]).query(click, k=1)
            if d <= self.radius_slider.value:
                self.history.append(self.curated.copy())
                removed = self.curated[idx, :2].copy()
                self.curated = np.delete(self.curated, idx, axis=0)
                self._redraw(f"Removed candidate at y={removed[0]:.2f}, x={removed[1]:.2f}.")
            else:
                self._redraw(f"No candidate within {self.radius_slider.value:.1f} px.")
        else:
            self.history.append(self.curated.copy())
            yx = self._nearest_local_maximum(click, self.refine_slider.value)
            self.curated = np.vstack([self.curated, self._new_row(yx)])
            self._redraw(f"Added candidate at y={yx[0]:.2f}, x={yx[1]:.2f}.")

    def _undo(self, _):
        """Undo button: restore the previous state."""
        if self.history:
            self.curated = self.history.pop()
            self._redraw("Undid last edit.")
        else:
            self._redraw("Nothing to undo.")

    def _reset(self, _):
        """Reset button: go back to the original candidates (undoable)."""
        self.history.append(self.curated.copy())
        self.curated = self.original.copy()
        self._redraw("Reset to original candidates.")

    def _save(self, _):
        """Save button: store the current state in `saved` / `blobs`."""
        self.saved = self.curated.copy()
        self._redraw("Saved. Use `curator.blobs` and run the mpfit refinement.")


def mpfit(
    main_image,
    initial_peaks,
    peak_runs=1,
    cut_point=2 / 3,
    tol_val=0.01,
    peakparams=False,
    show_progress=True,
    med_dist=None,
    max_sigma_frac=None,
    maxfev=1000,
    window_frac=0.5,
    fit_background=True,
    exclude_edge=True,
):
    """
    Multi-Gaussian peak refinement (mpfit).

    For each starting position, a square window of +/- window_frac *
    med_dist is cut out. `peak_runs` rotated Gaussians are fitted one after
    another, each to the residual left by the previous ones. The refined
    position is the amplitude-weighted mean of the Gaussian centres that
    lie within cut_point * med_dist of the start.

    window_frac=1, fit_background=False, peak_runs=16 reproduces the
    original method. The defaults (0.5, True, 1) keep neighbouring columns
    out of the window and let a constant background take the baseline, so
    the Gaussian fits the column itself instead of the whole bright patch.
    With the background fitted, one run already describes the column;
    extra runs mostly fit noise, which adds scatter and inflates
    position_err. On a synthetic test lattice (sigma 3.8 px, spacing
    18.5 px) the true RMS position error was 0.11 px with the defaults,
    vs 1.1 px for the original settings.

    Parameters
    ----------
    main_image : 2D array
    initial_peaks : (N, >=2) array of (y, x, ...), e.g. blob_log output
    peak_runs : number of Gaussians fitted per column (default 1;
        original method: 16)
    cut_point : centres within cut_point * med_dist of the start are used
    tol_val : ftol and xtol of curve_fit
    peakparams : if True, also return the statistics dict (see below)
    show_progress : tqdm progress bar
    med_dist : override the median nearest-neighbour spacing (pixels).
        Required when there is only one peak.
    max_sigma_frac : optional. If set, Gaussians whose larger sigma exceeds
        max_sigma_frac * med_dist are left out of the weighted mean (they
        are still fitted and subtracted). Use it if very broad
        "background" Gaussians centred on the window pull positions back
        toward the start. None = original behaviour.
    maxfev : max function evaluations per Gaussian fit.
    window_frac : float
        Fit-window half-size as a fraction of med_dist (default 0.5, so the
        window reaches about halfway to the neighbours). 1.0 = original.
    fit_background : bool
        Fit a constant background together with each Gaussian (default
        True). False = original model with no offset.
    exclude_edge : bool
        Skip starting positions whose fit window does not lie completely
        inside the image (closer than window_frac * med_dist to an edge).
        Cut-off windows give biased positions. Default True. The skipped
        positions are in stats["edge_peaks"]. False = fit every position.

    Returns
    -------
    mpfit_peaks : (M, ...) array, one row per fitted position (M = N minus
        the edge positions if exclude_edge=True, otherwise M = N); columns
        0:2 hold the refined (y, x), any extra columns are 0 (as in the
        original stemtool function). All per-peak stats below have M rows.
    stats : dict, only if peakparams=True. N = peaks, R = peak_runs.

        Per Gaussian run, shape (N, R, ...):
          "params"       (N, R, 6)  x0, y0, theta_deg, sigma_x, sigma_y, amp
                                    (amp in image intensity units)
          "param_errors" (N, R, 6)  1-sigma standard errors from the fit
                                    covariance, sqrt(diag(pcov)); amp error
                                    in image units. NaN if not available.
          "dist"         (N, R)     distance of the centre from the start
          "run_status"   (N, R)     1 = fit ok, -1 = fit failed (curve_fit
                                    raised), 0 = not run (nothing left to
                                    fit in the window)
          "used"         (N, R)     bool, included in the weighted mean
          "rss"          (N, R)     residual sum of squares after this run
          "rmse"         (N, R)     sqrt(rss / n_pixels)
          "r2"           (N, R)     1 - rss / total sum of squares of the
                                    data this run was fitted to
          "nfev"         (N, R)     function evaluations used
          "background"   (N, R)     fitted constant background in image
                                    units (NaN if fit_background=False)
          "background_err" (N, R)   its 1-sigma error

        Per peak, shape (N, ...):
          "start"        (N, 2)  starting (y, x)
          "position"     (N, 2)  refined (y, x)
          "position_err" (N, 2)  propagated 1-sigma error of the weighted
                                 mean from the fitted centre errors:
                                 sqrt(sum(a_i^2 e_i^2)) / |sum(a_i)|
                                 (amplitude errors not propagated)
          "position_spread" (N, 2) amplitude-weighted std of the used
                                 Gaussian centres around the result
          "shift"        (N,)    distance between start and result
          "n_used"       (N,)    Gaussians included in the mean
          "n_failed"     (N,)    Gaussian fits that raised
          "total_amp"    (N,)    sum of used amplitudes
          "window_rmse"  (N,)    RMS of the final residual in the window
          "window_r2"    (N,)    1 - final residual energy / original
                                 sum of squares of the window
          "n_pixels"     (N,)    pixels in the window
          "fallback"     (N,)    True if no usable Gaussian; the start
                                 position was kept

        Also: "edge_peaks" (rows of initial_peaks skipped at the edge),
        "n_edge_excluded", "med_dist", "window_half" (px), "window_frac",
        "fit_background", "cut_point", "peak_runs", "param_names", and
        "peak_vals" (N, R, 4) = (y, x, dist, amp), the array the original
        function returned (failed / not-run rows: 0, 0, inf, 0).

        Quality assessment, added by assess_fit with default thresholds
        (call assess_fit(stats, ...) again to change them):
          "pos_err", "spread", "nn_dist", "flags", "suspect", "reason",
          "summary"  (see assess_fit)

        stats_to_dataframe(stats) turns this into pandas tables;
        save_fit_stats(stats, prefix) writes them to disk.

    Notes
    -----
    This code is adopted from Mukherjee et al., Adv. Struct. Chem. Imaging 6, 1 (2020),
    doi:10.1186/s40679-020-0068-y
    """
    initial_peaks = np.asarray(initial_peaks, dtype=np.float64)
    main_image = np.asarray(main_image, dtype=np.float64)
    if initial_peaks.ndim != 2 or initial_peaks.shape[1] < 2:
        raise ValueError("initial_peaks must be an (N, >=2) array of (y, x, ...)")

    N, R = len(initial_peaks), int(peak_runs)

    # warnings are silenced only inside this call, not for the session
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # typical column spacing; window half-size is a fraction of it
        med = median_spacing(initial_peaks, med_dist)
        hw = window_frac * med
        sigma_limit = None if max_sigma_frac is None else max_sigma_frac * med

        # drop starts whose window would be cut off by the image edge
        # (the spacing above is still estimated from all starts)
        if exclude_edge:
            H, W = main_image.shape
            ys, xs = initial_peaks[:, 0], initial_peaks[:, 1]
            inside = ((ys - hw >= 0) & (ys + hw <= H - 1)
                      & (xs - hw >= 0) & (xs + hw <= W - 1))
        else:
            inside = np.ones(len(initial_peaks), dtype=bool)
        edge_peaks = initial_peaks[~inside].copy()
        initial_peaks = initial_peaks[inside]
        N = len(initial_peaks)

        mpfit_peaks = np.zeros_like(initial_peaks, dtype=np.float64)

        # per-run results (N peaks x R Gaussian runs)
        params = np.full((N, R, 6), np.nan)
        perrs = np.full((N, R, 6), np.nan)
        dist = np.full((N, R), np.inf)
        # status of each run: 0 = not run, 1 = fit ok, -1 = fit failed
        status = np.zeros((N, R), dtype=np.int8)
        used = np.zeros((N, R), dtype=bool)
        rss = np.full((N, R), np.nan)
        rmse = np.full((N, R), np.nan)
        r2 = np.full((N, R), np.nan)
        nfev = np.zeros((N, R), dtype=np.int32)
        background = np.full((N, R), np.nan)
        background_err = np.full((N, R), np.nan)

        # per-peak results
        position = np.zeros((N, 2))
        position_err = np.full((N, 2), np.nan)
        position_spread = np.full((N, 2), np.nan)
        n_used = np.zeros(N, dtype=np.int32)
        n_failed = np.zeros(N, dtype=np.int32)
        total_amp = np.zeros(N)
        window_rmse = np.full(N, np.nan)
        window_r2 = np.full(N, np.nan)
        n_pixels = np.zeros(N, dtype=np.int32)
        fallback = np.zeros(N, dtype=bool)

        # row (yy) and column (xx) index of every pixel
        yy, xx = np.mgrid[0:main_image.shape[0], 0:main_image.shape[1]]

        for jj in _progress(range(N), show_progress, "Refining peaks (mpfit)"):

            ystart = initial_peaks[jj, 0]
            xstart = initial_peaks[jj, 1]

            # square window of +/- hw around the start position
            sub = np.logical_and(np.abs(yy - ystart) < hw,
                                 np.abs(xx - xstart) < hw)

            xvals = xx[sub].astype(np.float64)
            yvals = yy[sub].astype(np.float64)
            zdata = main_image[sub]   # original window data (kept)
            zvals = zdata.copy()      # residual, reduced after each run
            n_pixels[jj] = zvals.size

            # window entirely outside the image -> keep the start position
            if zvals.size == 0:
                position[jj] = (ystart, xstart)
                fallback[jj] = True
                mpfit_peaks[jj, 0:2] = (ystart, xstart)
                continue

            xy = (xvals, yvals)
            zcalc = np.zeros_like(zvals)  # model of the previous run

            for ii in range(R):

                # subtract the previous Gaussian from the residual
                zvals = zvals - zcalc
                # reset, so a failed fit is not subtracted twice
                zcalc = np.zeros_like(zvals)

                zmin = np.min(zvals)
                zmax = np.max(zvals)
                scale = zmax - zmin

                if scale < 1e-12:
                    break  # nothing left to fit; remaining runs stay "not run" (0)

                # fit on data rescaled to 0..1 (well-conditioned for curve_fit)
                zgaus = (zvals - zmin) / scale

                if fit_background:
                    # background guess: a low level of the window (10th
                    # percentile); the moments are taken above it
                    b0 = float(np.percentile(zgaus, 10))
                    initial_guess = initialize_gauss2D(
                        xvals, yvals, np.clip(zgaus - b0, 0, None))
                    initial_guess = np.append(initial_guess, b0)
                else:
                    initial_guess = initialize_gauss2D(xvals, yvals, zgaus)

                # bounds: centre within +/- hw of the guess, any angle,
                # sigma up to 2.5 * hw, amplitude within +/- 2.5 * guess,
                # background (if fitted) within -1..1 of the 0..1 data
                lower_bound = [
                    initial_guess[0] - hw,
                    initial_guess[1] - hw,
                    -180,
                    1e-6,
                    1e-6,
                    -2.5 * abs(initial_guess[5]),
                ]
                upper_bound = [
                    initial_guess[0] + hw,
                    initial_guess[1] + hw,
                    180,
                    2.5 * hw,
                    2.5 * hw,
                    2.5 * abs(initial_guess[5]),
                ]
                if fit_background:
                    lower_bound.append(-1.0)
                    upper_bound.append(1.0)
                lower_bound = np.array(lower_bound)
                upper_bound = np.array(upper_bound)
                # keep the starting guess strictly inside the bounds
                p0 = np.clip(initial_guess, lower_bound + 1e-9, upper_bound - 1e-9)

                try:
                    popt, pcov, infodict, _, _ = spo.curve_fit(
                        gaussian_2d_rotated,
                        xy,
                        zgaus,
                        p0=p0,
                        bounds=(lower_bound, upper_bound),
                        ftol=tol_val,
                        xtol=tol_val,
                        maxfev=maxfev,
                        full_output=True,
                    )
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    # fit did not converge: mark as failed, subtract nothing,
                    # and try the next run on the same residual
                    status[jj, ii] = -1
                    n_failed[jj] += 1
                    continue

                status[jj, ii] = 1  # fit ok
                nfev[jj, ii] = int(infodict.get("nfev", 0))

                # store parameters with amp (and background) back in image
                # intensity units
                p_real = popt[:6].copy()
                p_real[5] = popt[5] * scale
                params[jj, ii] = p_real
                if fit_background:
                    background[jj, ii] = popt[6] * scale + zmin

                # 1-sigma parameter errors from the covariance matrix
                if pcov is not None and np.all(np.isfinite(pcov)):
                    e = np.sqrt(np.clip(np.diag(pcov), 0, None))
                    e[5] *= scale
                    perrs[jj, ii] = e[:6]
                    if fit_background:
                        background_err[jj, ii] = e[6] * scale

                # distance of this Gaussian's centre from the start position
                dist[jj, ii] = np.hypot(popt[0] - xstart, popt[1] - ystart)

                # model in image units (incl. background if fitted);
                # subtracted at the start of the next run
                zcalc = gaussian_2d_rotated(xy, *popt) * scale + zmin

                # goodness of fit of this run. The residual's mean is removed:
                # zcalc carries the constant zmin, which shifts the residual
                # level from run to run without changing any fitted shape.
                resid = zvals - zcalc
                resid = resid - resid.mean()
                rss[jj, ii] = float(np.sum(resid ** 2))
                rmse[jj, ii] = np.sqrt(rss[jj, ii] / zvals.size)
                tss = float(np.sum((zvals - zvals.mean()) ** 2))
                r2[jj, ii] = 1.0 - rss[jj, ii] / tss if tss > 0 else np.nan

            # goodness of fit of all runs together vs. the original window
            final_resid = zvals - zcalc
            final_resid = final_resid - final_resid.mean()  # drop constant offset
            window_rmse[jj] = np.sqrt(np.mean(final_resid ** 2))
            tss0 = float(np.sum((zdata - zdata.mean()) ** 2))
            window_r2[jj] = 1.0 - np.sum(final_resid ** 2) / tss0 if tss0 > 0 else np.nan

            # which Gaussians count: successful fits close to the start
            sel = (status[jj] == 1) & (dist[jj] < cut_point * med)
            if sigma_limit is not None:
                big = np.fmax(params[jj, :, 3], params[jj, :, 4])
                sel &= np.nan_to_num(big, nan=np.inf) <= sigma_limit
            used[jj] = sel

            amps = params[jj, sel, 5]
            cy = params[jj, sel, 1]
            cx = params[jj, sel, 0]
            total = np.sum(amps)
            total_amp[jj] = total
            n_used[jj] = int(sel.sum())

            if abs(total) < 1e-12:
                # no usable Gaussian -> keep the start position
                y_mp, x_mp = ystart, xstart
                fallback[jj] = True
            else:
                # refined position = amplitude-weighted mean of the centres
                y_mp = np.sum(cy * amps) / total
                x_mp = np.sum(cx * amps) / total

                # propagated error of the weighted mean
                ey = perrs[jj, sel, 1]
                ex = perrs[jj, sel, 0]
                if np.all(np.isfinite(ey)) and np.all(np.isfinite(ex)):
                    position_err[jj] = (np.sqrt(np.sum((amps * ey) ** 2)) / abs(total),
                                        np.sqrt(np.sum((amps * ex) ** 2)) / abs(total))
                # how scattered the used centres are around the result
                wa = np.abs(amps)
                if wa.sum() > 0:
                    position_spread[jj] = (
                        np.sqrt(np.sum(wa * (cy - y_mp) ** 2) / wa.sum()),
                        np.sqrt(np.sum(wa * (cx - x_mp) ** 2) / wa.sum()),
                    )

            position[jj] = (y_mp, x_mp)
            mpfit_peaks[jj, 0:2] = (y_mp, x_mp)

    if not peakparams:
        return mpfit_peaks

    # legacy (y, x, dist, amp) array; failed / not-run rows are 0, 0, inf, 0
    peak_vals = np.zeros((N, R, 4))
    peak_vals[:, :, 0] = np.nan_to_num(params[:, :, 1])
    peak_vals[:, :, 1] = np.nan_to_num(params[:, :, 0])
    peak_vals[:, :, 2] = dist
    peak_vals[:, :, 3] = np.nan_to_num(params[:, :, 5])

    stats = {
        "params": params,
        "param_errors": perrs,
        "dist": dist,
        "run_status": status,
        "used": used,
        "rss": rss,
        "rmse": rmse,
        "r2": r2,
        "nfev": nfev,
        "background": background,
        "background_err": background_err,
        "start": initial_peaks[:, 0:2].copy(),
        "position": position,
        "position_err": position_err,
        "position_spread": position_spread,
        "shift": np.hypot(position[:, 0] - initial_peaks[:, 0],
                          position[:, 1] - initial_peaks[:, 1]),
        "n_used": n_used,
        "n_failed": n_failed,
        "total_amp": total_amp,
        "window_rmse": window_rmse,
        "window_r2": window_r2,
        "n_pixels": n_pixels,
        "fallback": fallback,
        "peak_vals": peak_vals,
        "edge_peaks": edge_peaks,
        "n_edge_excluded": len(edge_peaks),
        "med_dist": med,
        "window_half": hw,
        "window_frac": window_frac,
        "fit_background": fit_background,
        "cut_point": cut_point,
        "peak_runs": R,
        # column names of "params" / "param_errors" (gaussian_2d_rotated order)
        "param_names": ("x0", "y0", "theta_deg", "sigma_x", "sigma_y", "amp"),
    }
    assess_fit(stats)  # flags + summary with default thresholds
    return mpfit_peaks, stats


# ---------------------------------------------------------------------------
# Step 4: quality assessment (position error, failures, sub-pixel check)
# ---------------------------------------------------------------------------

def _nanmedian(a):
    """Median ignoring NaN/inf; NaN (no warning) if there is nothing finite."""
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def assess_fit(
    stats,
    weak_frac=0.5,
    shift_frac=0.5,
    duplicate_frac=0.3,
    min_window_r2=None,
):
    """
    Flag columns where mpfit failed and summarise position error, failure
    rate and sub-pixel behaviour. Results are stored IN `stats` (and the
    same dict is returned). mpfit calls this with the default thresholds;
    call it again to use other thresholds.

    A column is flagged ("suspect") if any of these is True:
      "fallback"  : no usable Gaussian (n_used == 0 or fallback); the
                    start position was kept, so the position is not refined.
      "weak"      : total_amp < weak_frac * median total_amp of the
                    non-fallback columns. Empty site, vacancy, or a false
                    detection on background / noise.
      "shifted"   : shift > shift_frac * med_dist. The fit wandered away
                    from the start, usually toward a neighbour.
      "duplicate" : another refined column lies closer than
                    duplicate_frac * med_dist. Two starts converged onto
                    the same atom (both are flagged).
      "poor_fit"  : window_r2 < min_window_r2 (or NaN). Off by default
                    (min_window_r2=None): mpfit's later Gaussians have no
                    background term and the window holds neighbouring
                    columns, so window_r2 is often low or negative even
                    when the position is good. Only use it to compare
                    columns within one image.

    Note: mpfit only refines the positions it is given. Atoms the peak
    finder missed are not visible here; find those by comparison with the
    expected lattice.

    Parameters
    ----------
    stats : dict from mpfit(..., peakparams=True).
    weak_frac, shift_frac, duplicate_frac : float
    min_window_r2 : float or None (None = poor_fit flag off)
        Thresholds above. shift_frac and duplicate_frac are fractions of
        stats["med_dist"]. Tune them by looking at histograms of the data.

    Adds to stats
    -------------
    "pos_err" (N,)  : sqrt(y_err^2 + x_err^2), statistical 1-sigma position
                      error in px (a lower bound: systematic errors such as
                      drift or scan distortion are not included).
    "spread"  (N,)  : sqrt(y_spread^2 + x_spread^2) in px.
    "nn_dist" (N,)  : distance to the nearest other refined column (px).
    "flags"         : dict of the boolean (N,) arrays above.
    "suspect" (N,)  : True if any flag is set.
    "reason"  (N,)  : flag names joined by ";" ("" = ok).
    "summary"       : dict, see below.

    summary
    -------
    n_peaks             : number of fitted columns.
    n_failed            : columns whose fit failed (suspect: any flag set,
                          incl. curve_fit failures, which end as fallback).
                          These positions are missing / unreliable.
    precision_px        : median position error (pos_err) of the ok
                          columns, in px. The sub-pixel resolution of the
                          positions (statistical; drift and scan
                          distortion not included).
    fit_rmse            : median RMS of the fit residual (window_rmse) of
                          the ok columns, in image intensity units.
    iterations          : median function evaluations per Gaussian fit.
    pixel_locking_ratio : fraction of ok positions within 0.1 px of a whole
                          pixel, divided by 0.2 (the value for no locking).
                          ~1 = true sub-pixel positions, clearly > 1 =
                          positions stick to pixel centres.
    """
    med = stats["med_dist"]
    pos = stats["position"]
    N = len(pos)

    # --- per-column flags ---------------------------------------------
    fallback = np.asarray(stats["fallback"]) | (stats["n_used"] == 0)

    amp = stats["total_amp"]
    ref_amp = _nanmedian(amp[~fallback])
    weak = ~fallback & (amp < weak_frac * ref_amp)

    shifted = stats["shift"] > shift_frac * med

    nn = nearest_neighbor_distances(pos)
    duplicate = np.nan_to_num(nn, nan=np.inf) < duplicate_frac * med

    if min_window_r2 is None:
        poor_fit = np.zeros(N, dtype=bool)
    else:
        poor_fit = np.nan_to_num(stats["window_r2"], nan=-np.inf) < min_window_r2

    flags = {
        "fallback": fallback,
        "weak": weak,
        "shifted": shifted,
        "duplicate": duplicate,
        "poor_fit": poor_fit,
    }
    suspect = np.zeros(N, dtype=bool)
    for f in flags.values():
        suspect |= f
    reason = np.array([";".join(k for k, f in flags.items() if f[i])
                       for i in range(N)], dtype=object)
    ok = ~suspect

    # --- position error -----------------------------------------------
    pos_err = np.hypot(stats["position_err"][:, 0], stats["position_err"][:, 1])
    spread = np.hypot(stats["position_spread"][:, 0], stats["position_spread"][:, 1])

    # --- pixel-locking check ------------------------------------------
    # fractional parts of the ok positions; uniform -> 20 % lie within
    # 0.1 px of a whole pixel
    frac = (pos[ok] % 1).ravel()
    if frac.size:
        near_integer = float(np.mean(np.minimum(frac, 1 - frac) < 0.1))
    else:
        near_integer = float("nan")

    # function evaluations of the successful Gaussian fits
    ran = stats["run_status"] == 1

    summary = {
        "n_peaks": int(N),
        "n_failed": int(suspect.sum()),
        "precision_px": _nanmedian(pos_err[ok]),
        "fit_rmse": _nanmedian(stats["window_rmse"][ok]),
        "iterations": _nanmedian(stats["nfev"][ran]),
        "pixel_locking_ratio": near_integer / 0.2,
    }

    stats.update({
        "pos_err": pos_err,
        "spread": spread,
        "nn_dist": nn,
        "flags": flags,
        "suspect": suspect,
        "reason": reason,
        "summary": summary,
    })
    return stats


def save_fit_stats(stats, prefix):
    """
    Save mpfit statistics to disk.

    Writes
    ------
    <prefix>_peaks.csv    : one row per column (positions, errors, flags).
    <prefix>_runs.csv     : one row per (column, Gaussian run).
    <prefix>_summary.json : stats["summary"] (if assess_fit has run).

    Parameters
    ----------
    stats : dict from mpfit(..., peakparams=True).
    prefix : str or path, e.g. "results/sample1".

    Returns
    -------
    list of the written file paths.
    """
    import json

    peaks_df, runs_df = stats_to_dataframe(stats)
    paths = [f"{prefix}_peaks.csv", f"{prefix}_runs.csv"]
    peaks_df.to_csv(paths[0], index=False)
    runs_df.to_csv(paths[1], index=False)
    if "summary" in stats:
        paths.append(f"{prefix}_summary.json")
        with open(paths[2], "w") as fh:
            # NaN is written as null so the file is valid JSON
            clean = json.loads(json.dumps(stats["summary"]).replace("NaN", "null"))
            json.dump(clean, fh, indent=2)
    return paths


def stats_to_dataframe(stats):
    """
    Convert mpfit statistics to two pandas DataFrames.

    Parameters
    ----------
    stats : dict returned by mpfit(..., peakparams=True).

    Returns
    -------
    peaks_df : one row per atomic column (start, result, errors, quality).
    runs_df  : one row per (column, Gaussian run) with all fit parameters,
               their errors (<name>_err) and fit statistics.
    """
    N, R = stats["dist"].shape
    peaks_df = pd.DataFrame({
        "peak": np.arange(N),
        "y_start": stats["start"][:, 0],
        "x_start": stats["start"][:, 1],
        "y": stats["position"][:, 0],
        "x": stats["position"][:, 1],
        "y_err": stats["position_err"][:, 0],
        "x_err": stats["position_err"][:, 1],
        "y_spread": stats["position_spread"][:, 0],
        "x_spread": stats["position_spread"][:, 1],
        "shift": stats["shift"],
        "n_used": stats["n_used"],
        "n_failed": stats["n_failed"],
        "total_amp": stats["total_amp"],
        "window_rmse": stats["window_rmse"],
        "window_r2": stats["window_r2"],
        "n_pixels": stats["n_pixels"],
        "fallback": stats["fallback"],
    })

    # quality columns from assess_fit (present unless it was skipped)
    if "flags" in stats:
        peaks_df["pos_err"] = stats["pos_err"]
        peaks_df["spread"] = stats["spread"]
        peaks_df["nn_dist"] = stats["nn_dist"]
        for name, f in stats["flags"].items():
            peaks_df["flag_" + name] = f
        peaks_df["suspect"] = stats["suspect"]
        peaks_df["reason"] = stats["reason"]

    # (N, R) arrays flattened peak by peak: peak 0 runs 0..R-1, peak 1, ...
    cols = {
        "peak": np.repeat(np.arange(N), R),
        "run": np.tile(np.arange(R), N),
    }
    for k, name in enumerate(stats["param_names"]):
        cols[name] = stats["params"][:, :, k].ravel()
        cols[name + "_err"] = stats["param_errors"][:, :, k].ravel()
    for key in ("dist", "run_status", "used", "rss", "rmse", "r2", "nfev",
                "background", "background_err"):
        if key in stats:
            cols[key] = stats[key].ravel()
    runs_df = pd.DataFrame(cols)
    return peaks_df, runs_df
