# Laboratory Sample Accessioning – Cylindrical Barcode & Computer Vision

**computer-vision-automation · Research prototype · Phase 7**

A camera facing a cylindrical tube can lose sight of one end of a barcode as the label wraps around the tube. This project uses two flat mirrors to capture three views in one photograph. The current prototype estimates where the printed bars end and how far the tube has rotated.

**Start here:** [Rerun the supplied images](#rerun-the-supplied-images) · [Process new photographs](#process-new-photographs) · [Read the results](#read-the-results) · [Earlier experiments](#earlier-experiments)

The current workflow is semi-automatic. A reviewer identifies the tube outlines and approximate barcode endpoints. Python refines those positions and estimates angles. Automatic decoding, complete 360° coverage and patient identification remain unvalidated.

## Rerun the supplied images

Use **Windows Command Prompt (CMD)**. Start at the root of the cloned repository. The commands assume the original photographs and calibration data are present. No new calibration is needed for these unchanged files.

### 1. Set up Python

Run each command separately. If a command fails, resolve it before continuing. Create a local virtual environment after cloning or moving the repository.

~~~cmd
cd phase_7
dir "Individual_180mm\Individual\analyze.py"
dir "sample_proto_2_individual\0.jpg"
py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install numpy scipy Pillow matplotlib
~~~

In later CMD sessions, enter `phase_7` and run `call .venv\Scripts\activate.bat` again.

### 2. Run the reviewed series

~~~cmd
python Individual_180mm\Individual\analyze.py --root sample_proto_2_individual --circumference 40 --output results_rerun
~~~

The 40 mm circumference reproduces the original analysis. Measure the circumference at the barcode band before using a different tube. The analyzer reads camera and mirror geometry from each calibration record. Its command line does not set the mirror angle or camera distance.

### 3. Inspect the outputs

~~~cmd
explorer results_rerun
start "" "results_rerun\130.jpg"
start "" "results_rerun\rotation.png"
type results_rerun\summary.csv
~~~

Expect 19 annotated JPGs, three CSV files and one rotation plot. The separate visualization scripts from earlier experiments are optional. Repeating the command replaces files in `results_rerun` and leaves the original `Individual_180mm\Individual\results` folder intact.

## Phase 7 setup

| Parameter | Value used for this series |
|---|---|
| Camera lens centre to tube axis | 180 mm |
| Tube centre and camera position | (0, 0) and (0, 180) mm |
| Nominal mirror centres | (−26, −15) and (+26, −15) mm |
| Reflective area per mirror | 30 mm wide × 50 mm high |
| Included angle | 113.11° nominal |
| Mirror face tilt in top view | 33.445° from the horizontal axis |
| Nominal inner gap | 26.97 mm |
| Rectification | 10 px/mm nominal, 300 × 500 px |
| Nominal template radius | 6.5 mm |
| Radius used by the analyzer | 40 / (2π) ≈ 6.37 mm, provisional |

Coordinates use +X toward image right and +Y toward the camera. The earlier 200 mm placement template and the Phase 4 hinge-based measurements refer to different configurations.

## How the measurement works

1. **Calibrate each mirror.** Select its glass edges. Intersect the fitted lines to obtain four corners. A homography maps the mirror to a rectangle. This corrects perspective on the glass. The reflected tube still appears curved.
2. **Identify the printed ends.** In the original photo, mark the unnumbered end of the bars as **blue** (leading) and the end beside the digits as **green** (trailing). These names follow the physical ends as the tube turns. A mirror reverses their apparent order. The paper border and tube outline are separate features.
3. **Refine the edge pixels.** Smooth the grayscale image with a Gaussian filter (σ = 0.85 px). On each of 75 rows, test 13 columns around the reviewed position. Compare brightness two pixels on either side. For this label orientation, direct blue goes light to dark and direct green goes dark to light. Reflections reverse these checks.
4. **Reject weak or ambiguous points.** Keep the strongest interior peak if its signed brightness difference is at least 25. Reject samples outside the rectified mirror or too near the tube silhouette. The score measures contrast, not angular accuracy.
5. **Estimate angles.** Map each mirror pixel and both tube limits through the same homography. Direct-camera points stay in original pixels. Estimate each angle before taking a median. Require at least eight valid rows per endpoint per view. Combine available view medians with equal weight, accounting for angles that cross 0°.

### Two geometry calculations

For camera position **C**, a point **M** on a mirror and unit normal **n**, the reflected camera is **V = C − 2n[(C − M) · n]**. A ray from V through the glass can intersect the tube twice. The nominal calculation uses the first positive entry into the cylinder and rejects misses and tangencies.

The reported estimate uses the observed tube limits to reduce sensitivity to lateral alignment errors. Let **u** be the endpoint column, **L** and **H** the outline columns, **D** the real or virtual camera distance to the tube axis and **r** the radius.

~~~text
q      = (2u - L - H) / (H - L)
delta  = atan(q * tan(asin(r / D)))
offset = asin(D * sin(delta) / r) - delta
axis   = atan2(-Vx, Vy)
~~~

Keep points with |q| < 0.92. Use the real camera position for the direct view. Subtract the offset for direct vision and add it for a reflection. Convert radians to degrees and wrap to 0–360°. The model assumes an upright circular tube and a near-centred pinhole view.

## Read the results

| File | What to inspect |
|---|---|
| `<capture>.jpg` | Three views with gold outline ticks, search rings, blue and green samples, and grey rejected points |
| `summary.csv` | Camera bearings, endpoint separation and movement from the first image |
| `samples.csv` | Original and view coordinates, contrast, nominal mirror-ray angles and local estimates |
| `audit.csv` | Corner reprojection residuals for individually calibrated mirrors |
| `rotation.png` | Estimated movement compared with nominal filename increments |

The summary uses `local_deg`. A blank `nominal_mirror_deg` is normal for the direct camera and can indicate a ray miss in a mirror. Investigate disagreements between models or views before relying on an estimate.

### Which angle should I use?

| Question | Measurement | Capture 130 |
|---|---|---:|
| Where is blue relative to camera front? | `blue`, clockwise from above | 324.33° |
| Where is green relative to camera front? | `green` | 181.62° |
| Where is blue on the left-zero drawing? | (90° − blue) modulo 360° | 125.67° |
| How far has blue moved since image 0? | `blue_decreasing_rotation` | 128.70° |
| How far has green moved since image 0? | `green_decreasing_rotation` | 127.20° |
| What is the clockwise blue-to-green separation? | `clockwise` | 217.29° |
| What is the smaller separation? | `short_arc` | 142.71° |

The drawing runs from **left 0° → camera front 90° → right 180°**. Its positive direction is opposite the stored camera convention. In image 0, blue was approximately −3.03° on the drawing, which explains the difference between position and movement. Both mirrors share the same reference.

To measure rotation, follow one edge across captures. To measure barcode width, compare both ends in one capture and confirm which arc contains the stripes. Neither separation alone establishes visibility, overlap or blind sectors. The earlier 135° tape estimate is not a target for this series.

### Phase 7 validation

The series contains 19 images from 0° through 180° in nominal 10° steps. The supplied set has 18 individual calibration records from 0° through 170°. For 180°, the analyzer uses estimated corners and geometry from 170° if the record is missing. A real record takes priority. The estimated frame is excluded from the plot and aggregate errors.

| Movement compared with filename | Comparisons | Mean absolute error | Root mean square error |
|---|---:|---:|---:|
| Blue leading edge | 17 | 3.28° | 4.11° |
| Green trailing edge | 17 | 6.64° | 8.53° |

Image 0 defines the movement baseline. The remaining 17 individually calibrated frames provide the comparisons. These errors measure agreement with nominal steps. They do not establish absolute accuracy against a calibrated rotation stage.

At capture 140, the direct and right-mirror blue estimates differ by about 15°. The current averaging procedure can conceal this disagreement. Inspect both views. A small corner residual checks the homography arithmetic only.

## Process new photographs

### 1. Prepare a separate run

From `phase_7` with the environment active, choose unused folder names. Keep the supplied review unchanged.

~~~cmd
mkdir sample_new
mkdir Individual_new
copy /-Y Individual_180mm\Individual\analyze.py Individual_new\analyze.py
python -m pip install opencv-python
python two_mirror_calibration_180mm.py --help
~~~

Place original JPEGs in `sample_new`. Use integer filenames such as `0.jpg`, `10.jpg` and `20.jpg`. Keep camera position, zoom, focus, lighting and tube height fixed. Record actual rotations independently. Start with both endpoints identifiable across the three views.

### 2. Calibrate the images

Check that the local 180 mm script accepts a positional image, `--mode edge` and `--out-dir` before using this V5-style example. The exact 180 mm GUI options have not been verified.

~~~cmd
python two_mirror_calibration_180mm.py "sample_new\0.jpg" --mode edge --out-dir "sample_new\calibration_0"
~~~

Follow the GUI prompts for the left mirror, right mirror and middle tube. Save before quitting. Repeat for each image, changing both the filename and output suffix. Check that the first output has this structure:

~~~text
sample_new/
  0.jpg
  calibration_0/
    0/
      calibration_record.json
      left_mirror_rectified_raw.png
      right_mirror_rectified_raw.png
~~~

Verify the 180 mm camera position, 30 × 50 mm glass, 10 px/mm scale, corner order and 300 × 500 PNGs. The individual analyzer expects one record per image. A fixed rig alone does not verify that old corners still align. Never reuse the example's estimated 180° corners on a new photo.

### 3. Prepare a fresh review

The analyzer reads `review.csv` next to its own script. Changing `--root` only changes the photo directory. Run the following Python command as **one line** in CMD. It copies the column names, sorts photos numerically and calculates a SHA-256 fingerprint for each original. It refuses to overwrite an existing review.

~~~cmd
python -c "import csv,hashlib,pathlib; P=pathlib.Path; photos=sorted(P('sample_new').glob('*.jpg'),key=lambda p:int(p.stem)); assert len(photos)>1 and photos[0].stem=='0','Check photos'; fields=next(csv.reader(open('Individual_180mm/Individual/review.csv'))); f=open('Individual_new/review.csv','x',newline=''); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(dict(id=p.stem,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in photos); f.close()"
notepad Individual_new\review.csv
~~~

Read pixel coordinates from each original JPEG, with (0, 0) at the top left. Fill each row and preserve the header, IDs, hashes and numerical order.

| Field | What to enter |
|---|---|
| `y` | One reference row crossing the barcode band. Keep rows y−53 through y+21 inside the photo. |
| `Lmin,Lmax,Dmin,Dmax,Rmin,Rmax` | Left and right tube outline columns for all three views at that height |
| `Lblue,Dblue,Rblue` | Approximate unnumbered bar-end column in each available view |
| `Lgreen,Dgreen,Rgreen` | Approximate numbered bar-end column in each available view |

Leave uncertain endpoint cells empty. Keep seeds at least eight pixels from the image border. For example, the supplied capture 130 uses row 443, direct blue at x = 948 and left-mirror green at x = 760. The right mirror has no reviewed endpoint.

### 4. Run the new series

~~~cmd
set /p "MM=Measured circumference in mm: "
python Individual_new\analyze.py --root sample_new --circumference "%MM%" --output Individual_new\results
explorer Individual_new\results
~~~

Enter a positive number without units. This analyzer expects a rotation series. A single file such as `sample1\img.jpg` can be calibrated separately, but it cannot supply a rotation comparison by itself.

### Troubleshooting

| Symptom | Check |
|---|---|
| Python cannot open the script | Run `cd` and `dir Individual_180mm\Individual` from CMD. Check the nested folder. |
| Reviewed source mismatch | Restore the original photo or review the changed image again. |
| Missing calibration | Verify `calibration_<id>/<id>/calibration_record.json` and both raw PNGs. |
| Missing angle or failed plot | Check seeds, glare and visibility in the first and later frames. Do not invent missing endpoints. |
| Unexpected jump | Compare the same endpoint across views and check outline placement and tube tilt. |

## Earlier experiments

| Phase | Work completed |
|---|---|
| 1 – Cylindrical flattening | Selected label regions, corrected perspective and used OpenCV remapping to flatten the curved image. Explored radius, centre shift, width and contrast. |
| 2 – Reflected images | Investigated reversing, aligning and combining reflected images with the direct view. |
| 3 – Mirror calibration | Estimated corners from selected edge lines and rectified each mirror independently using homographies. |
| 4 – Reflection geometry | Compared a hinge-referenced top-down model with apparent mirror-plane positions in four photographs. |
| 7 – Angular reconstruction | Tracked reviewed printed endpoints across three views and tested rotation estimates on a 180 mm rig. |

### Phase 4 hardware and validation

This historical rig used approximately 150 × 100 mm mirrors at 99°. The inner gap measured 11 mm at the top and 8 mm at the bottom, with 9.5 mm used in the model. The 1× main camera was 240 mm from the hinge with zero assumed lateral offset. The flask had approximately 13 mm outer diameter, 11 mm inner diameter and a 15 mm cap.

All entries below are millimetres. Flask position was measured from the physical hinge.

| Flask position | Measured left | Measured right | Predicted |
|---:|---:|---:|---:|
| 30 | 27.29 | 25.82 | 28.39 |
| 50 | 46.88 | 46.12 | 47.50 |
| 70 | 62.24 | 62.53 | 64.15 |
| 100 | 84.47 | 82.47 | 85.44 |

Across eight readings, mean absolute error was **1.64 mm** and maximum absolute error was **2.97 mm**. These measurements describe apparent positions on the mirror plane. They do not measure 3D flask position or Phase 7 angular accuracy.

## Repository guide

| File or directory | Purpose |
|---|---|
| `test1phase2.py` | Cylindrical image flattening |
| `test2phase1.py` | Mirror inversion and flattening |
| `two_mirror_calibration_v3_1.py`, `two_mirror_calibration_v4_1.py` | Historical calibration implementations |
| `reflection_model_2d.py`, `reflection_model_2d_hinge_reference.py` | Early reflection models |
| `phase4_batch_measure.py` | Phase 4 photographic validation |
| `New_Barcode_Detection_Approach_Report.pdf` | Earlier technical report |
| `phase_7/two_mirror_calibration_180mm.py` | Calibration entry point for the 180 mm setup |
| `phase_7/Individual_180mm/Individual/` | Current analyzer, reviewed coordinates, estimated corners and example results |
| `phase_7/sample_proto_2_individual/` | Original series and individual calibration outputs |

## Limitations and next steps

- Automate barcode localization and verify endpoint identity using the printed digits.
- Repeat reviewed measurements to quantify variation between operators.
- Measure mirror poses, tube circumference and physical zero independently. Validate rotations using a calibrated stage.
- Model lens distortion, glass thickness, tilt and height-dependent mirror gaps.
- Flag disagreement between views before combining them. Measure visibility limits separately to estimate overlap and gaps.
- Evaluate decoding success across label types, lighting conditions and unseen tubes.

For reproducibility, retain authorized original photographs, top views of the rig, calibration records, reviewed coordinates, rectified images, analysis outputs and dependency versions. Keep virtual environments and identifiable sample data out of public commits. Preserve previous experiments when revising the model.

## Intended use

This repository supports computer-vision research. It is not a validated laboratory accessioning or patient-identification system. Operational use requires independent technical validation, quality assurance and human verification.
