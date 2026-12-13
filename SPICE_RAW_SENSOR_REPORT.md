# SPICE-HL3 Phase 2 | Is the marker rotation supported by the ZED gyro?

**No.** Across the 1.800218 s between published images 0 and 20, the ZED gyro supports small angular motion on the scale seen by VO. The marker reports far more motion. The contrast holds on individual raw marker intervals and survives accounting for direction cancellation. This result is conditional on the recording's header times and sensor applicability. It does not establish which pose is physically correct.

Frozen source 0ea3a0c56f1078d9af2e57eebb93a6a6b49da66c, diagnostic branch `codex/spice-raw-sensor-audit`. Only saved VO and vision measurements were used. No new estimator runs, calibration changes, time or bias fitting, or other trajectories. See [preregistration](SPICE_RAW_SENSOR_PLAN.md).

## Common support

All 20 attempts have both gyro streams and both marker endpoints under the original gates. Camera headers run from 1726153517776277590 to 1726153519576495590 ns. The table gives degrees, elapsed milliseconds, source/target marker bracket width in ms, raw/processed sample counts inside the interval, largest raw/processed covering gap in ms, and median accepted forward-backward LK displacement magnitude in pixels. The latter also responds to translation, scene depth, exposure and tracking effects. All times in the CSV are exact integer nanoseconds. Use integer parsing to avoid spreadsheet rounding.

|IDs|Δ ms|VO|Marker|Gyro raw|Gyro data|Brackets|N|Max gaps|LK px|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0→1|99.98|0.01850|1.36711|0.00436|0.00436|23.63/29.99|15/15|17.517/17.517|0.0043|
|1→2|33.38|0.01753|0.97331|0.00348|0.00348|29.99/30.41|5/5|12.500/12.500|0.0044|
|2→3|99.89|0.02221|0.23066|0.00340|0.00352|30.41/39.81|12/11|17.500/22.500|0.0044|
|3→4|133.50|0.01993|2.89813|0.00596|0.00297|39.81/29.57|15/17|20.000/22.500|0.0043|
|4→5|66.59|0.01853|3.42822|0.00829|0.00607|29.57/39.69|6/6|25.000/22.500|0.0043|
|5→6|66.54|0.01788|0.47815|0.00330|0.00330|39.69/30.00|8/8|15.000/15.000|0.0042|
|6→7|66.84|0.01922|0.08668|0.00286|0.00255|30.00/40.05|7/7|30.000/22.500|0.0045|
|7→8|66.57|0.01626|0.22735|0.00340|0.00299|40.05/50.03|8/9|37.500/22.500|0.0044|
|8→9|133.49|0.01901|0.41319|0.00405|0.00326|50.03/48.31|14/15|37.500/20.000|0.0044|
|9→10|66.48|0.01138|0.87473|0.00342|0.00337|48.31/69.97|9/9|15.000/15.000|0.0044|
|10→11|66.58|0.01413|0.96697|0.00445|0.00445|69.97/69.97|6/6|25.000/25.000|0.0043|
|11→12|66.87|0.02011|0.08022|0.00140|0.00140|69.97/59.94|9/9|20.000/20.000|0.0042|
|12→13|66.57|0.02059|0.34818|0.00354|0.00354|59.94/40.00|5/5|30.000/30.000|0.0041|
|13→14|199.95|0.01287|0.68816|0.04593|0.04170|40.00/20.01|16/17|30.000/30.000|0.1416|
|14→15|200.04|0.07994|3.49816|0.05954|0.05954|20.01/39.93|11/11|37.500/37.500|1.0168|
|15→16|33.55|0.04255|0.43738|0.04162|0.04159|39.93/30.03|3/3|50.000/40.000|0.2562|
|16→17|99.83|0.05302|2.59161|0.05845|0.04928|30.03/50.66|5/6|50.000/40.000|0.7844|
|17→18|66.54|0.04221|2.25865|0.02984|0.02984|50.66/50.09|8/8|30.000/30.000|0.5835|
|18→19|66.89|0.02995|0.76189|0.03653|0.03672|50.09/39.79|5/5|30.000/30.000|0.5931|
|19→20|100.14|0.02661|0.41471|0.02985|0.03017|39.79/50.16|10/9|25.000/25.000|0.9668|

|Source|Sum of pair angles °|Net composed angle °|
|---|---:|---:|
|Frozen VO|0.522410|0.193007|
|Marker|23.023467|3.666558|
|ZED data_raw|0.353616|0.218670|
|ZED data|0.334082|0.199461|

|Pairwise scalar differences, n=20|MAE °|RMSE °|
|---|---:|---:|
|VO vs marker|1.125053|1.568532|
|Raw gyro vs VO|0.013270|0.014941|
|Raw gyro vs marker|1.133493|1.575161|
|Raw gyro vs data|0.001040|0.002416|

These compare magnitudes only. A rigid change of basis conjugates a relative rotation and preserves its angle. An inverse also preserves angle. Neither a constant axis change nor a lever arm can explain the scalar discrepancy for the same rigid motion over the same times. Agreement leaves the rotation axes untested. Net angles use ordered products of rotations, never scalar sums. No heading, camera ATE, full rotational or translational RPE is claimed.

## Recording and methods

The previous streaming extraction of `E:\SPICE-HL3\trajectory_F\rosbag\trajectoryF_stereo.mcap` (6,771,688,288 bytes, SHA256 ff04136f76cf92a8c0a781bf298bf193d359489d0d889ddfb7fc05deebb95dc6) visited 5,853 chunks in 20.88 s, checking CRC where supplied. The counter counts visited chunks even when CRC is absent. This analysis reused the extraction. All 7,200 raw PoseStamped headers, frame IDs, log and publish times, positions and quaternions matched the verified raw GT manifest exactly. All 21 camera headers and marker bracket identities matched the saved associations. Both previous diagnostics files passed the existing SHA256 manifest check. Saved smoke IDs, times and recomputed VO and marker angles agreed with the previous table to within 1e-8°.

### IMU

Both topics have prefix `/leo01/zed2/zed_node/imu/` and only frame `leo01/zed2_imu_link`. All angular velocities finite, no duplicate or reversed headers in either stream. The recorded sensor_msgs/Imu definition specifies rad/s. The [published article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12987981/) describes 60 Hz, the [preprint](https://arxiv.org/html/2506.22956v1) 100 Hz. Integration uses neither nominal frequency.

|Topic|All records|Full min/median/max Δ ms|Full gaps >50 ms|In span|In-span min/median/max Δ ms|Effective Hz inside|
|---|---:|---|---:|---:|---|---:|
|data_raw|15289|2.4975/9.99/2047.5|768|177|2.5/5.005/50|98.32|
|data|15325|2.4975/9.99/2047.5|733|181|2.5/5.005/40|100.55|

Gaps establish irregular availability, not an exact dropped-message count. Pairs 15 and 16 reach the inclusive 50 ms limit in the primary stream. Short fast motion between samples remains possible. The full-record gap counts preclude assuming later coverage.

At all 13,936 shared timestamps (172 in span), gyro vectors were exactly equal. The variants sample different subsets of the same hardware. Raw orientation was always identity with all-zero orientation covariance (unknown). Processed orientation varies and has distinct per-message covariance. Neither orientation field entered integration. The [vendor's wrapper discussion](https://community.stereolabs.com/t/weird-allan-variance-plot-for-gygroscope-zed-x/11811) describes orientation filtering and possible SDK corrections for another model. It does not identify this recording's software or bias history. Raw here means the ROS topic, without any additional corrections.

Both streams carry the same constant diagonal angular covariance (5.69456, 6.25947, 5.50632) × 10⁻¹⁰ (rad/s)² and acceleration covariance (0.0130342, 0.00786664, 0.0100657) (m/s²)². No covariance uses the ROS first-element −1 unavailable flag. These fields do not establish actual bias, bandwidth, clipping, timing accuracy or calibrated uncertainty. Raw angular speed median 0.1572°/s, peak 2.4341°/s. No independent bias or vibration calibration was applied.

For each interval keep the true bounding sample gaps, reject gaps >50 ms and never extrapolate. No duplicate resolution was needed. Interpolate rates linearly to the camera endpoints using integer time differences. For successive knots a,b, right multiply by Exp([½(ωa+ωb)Δt]×) in body coordinates. Four subdivisions change the integrated orientation by at most 0.00000219° per camera interval. This checks quadrature only. A separate conservative bound sums ½(‖ωa‖+‖ωb‖)Δt. By convexity this bounds angular path under the linear interpolation model even when axes reverse. It totals **0.744873°**, below the marker angle in each pair when compared pair by pair. It cannot bound unmeasured high-frequency physical motion.

### Marker stability

Only `/vrpn_mocap/ZED2_camera_marker/pose` was present, frame `world`. No other PoseStamped or independent base pose, marker TF edge, visibility count, fit residual, tracking-validity or confidence channel was found. The topic identifies a named object, not proof of its physical attachment. All header times unique and increasing. Full min/median/max spacing 0.184/30.018/1959.884 ms. Stored xyzw quaternion norms 0.999999922–1.000000154, normalized before conversion. Treat each as world-from-marker. Use shortest-arc interpolation only within 100 ms brackets. Relative angle is ‖Log(RᵢᵀRⱼ)‖. For direction comparisons express increments in world coordinates via Log(RⱼRᵢᵀ).

55 samples lie inside, plus two boundary samples. Records 29–85 span **1.830125 s**, slightly longer than the camera interval. Across those 56 raw steps, median spacing 33.680 ms, range 0.497–69.968 ms. Median rotation 0.831°, max 4.917°, sum 70.388°. 27 steps exceed 1°. Adjacent world-vector dot products were negative on 39/55 transitions including zero steps in the denominator. Records 30→31 and 75→76 repeated poses at distinct times. Median implied angular speed 26.69°/s. The 906.46°/s maximum comes from only 0.451° in 0.497 ms at 39→40, making interpretation particularly sensitive to timestamp semantics. All raw steps were retained.

Position steps had median 0.784 mm, maximum 3.545 mm. Median translation on >1° steps was 1.474 mm versus 0.303 mm otherwise. The 39→40 step also implies 801 mm/s from 0.398 mm. Position is not perfectly stationary or independent corroboration. On the same 56 marker steps, **54/56** angles exceed the corresponding gyro path bound. The two exceptions are the repeated poses. Thus camera-endpoint interpolation alone cannot explain the disagreement.

## Event checks

These ranges include the enclosing raw samples, so neighboring windows can overlap. See marker_steps.csv for the exact sensor intervals. Image MAD is mean absolute grayscale difference. Gyro peaks refer to the camera interval.

|Pair|Raw records|Notable marker step|Gyro peak °/s|MAD|Interpretation|
|---|---|---|---:|---:|---|
|0→1|29–34|33→34 1.966°|0.168|2.28|Tiny visual and gyro activity even with a large marker bracket step|
|3→4|37–43|42→43 4.290°|0.230|2.29|Several rapid changes, including the sub-ms step|
|4→5|42–45|43→44 4.917°|0.238|2.28|Reversal, followed by another 3.175° reversal. Raw gyro integrated just 0.00671° over 43→44|
|14→15|67–74|69→70 3.564°, 70→71 3.955° opposing|1.736|38.81|Clear increase across images and gyro, but the marker magnitude is unsupported|
|16→17|74–79|77→78 2.735°|1.039|35.37|Gyro and VO differ by about 0.0054°, with a limiting 50 ms gap|
|17→18|78–81|80→81 2.705°|1.205|30.71|Motion is visible, magnitude remains far below marker on both estimates|

Descriptively, pairs starting 0–12 have median LK 0.00435 px and sums VO 0.23526°, gyro 0.05188°, marker 12.37290°. This is a real residual disagreement between the two smaller signals. Pairs starting 13–19 have median LK 0.59311 px and sums 0.28715°, 0.30173°, 10.65057° respectively. The first two later intervals last about 200 ms each. At 14→15 rigid support fell to 847 from 1,680 at 0→1 and Kabsch measured 0.281° versus selected VO 0.080°. Visual estimates themselves have uncertainty. No flow-to-angle conversion or truth assumption was used.

## Applicability and evidence ranking

The recorded left camera **device** parent to IMU child TF expresses the IMU origin at (−2.000, −23.061, 0.217) mm in device axes. The separate left optical transform maps this to roughly (23.061, −0.217, −2.000) mm, consistent in scale with the JSON IMU entry. No such TF chain reaches the mocap marker. The paper describes M as global while the JSON names `zed2-left-to-marker/T_c_M`. Its rounded basis is not exactly orthonormal. The `zed2Left-to-leo2base` entry duplicates SPAD entries despite the recording's leo01 namespace. Neither this naming nor nominal zero t_d verifies the physical transform. A fixed transform alone would not reconcile angles.

The authors describe NTP clock synchronization. Median log minus header latency was 112.10 ms for left images, 45.07 ms for raw gyro, 44.65 ms for processed gyro and 1.21 ms for marker. These are recording latencies, not exposure corrections. Prior ±10/20 ms shifts did not resolve the discrepancy. Neither nominal clock settings nor acceptable brackets establish physical exposure, gyro sampling or VRPN measurement times.

|Priority and explanation|Support|Counterevidence or uncertainty|Discriminating evidence|
|---|---|---|---|
|1 B. Unstable marker orientation or reporting|Reversals, exact repeats, short bursts and 54 unmatched steps|Valid quaternions, plausible position scale and some coincident activity. No quality flags to prove mistracking|Native Motive body fit, marker visibility and per-frame residuals|
|2 D. Different event times|Variable header gaps, distinct record delays and sub-ms pose steps|Small shifts failed. Simple timing differences alone do not readily explain prolonged quiet gyro and images|Hardware exposure, SDK sample and native capture frame times versus ROS stamps|
|3 C. Different or nonrigid assembly|Missing measured marker link and conflicting metadata|Named ZED2 marker suggests intended association. A fixed axis convention cannot do this|Rigid-body definition, mount photo and run-specific object ID|
|4 E. Multiple effects|Early VO exceeds gyro, later visual methods disagree, sparse gyro gaps|No separation of individual errors from this short recording|Verify reference chain first, then assess residual differences on identical times|
|5 A. VO misses most rotation|VO can miss angular movement and shares image limitations with LK|Gyro independently lacks comparable peaks even before visible motion. Would require substantial additional sensor or timing error|Externally timed rigid-body rotation with independent rate reference|

**No-go for expanded accuracy benchmarking.** First obtain the original Trajectory F OptiTrack/Motive export for records 29–85 with native frame times, rigid-body definition and tracking residuals, plus the VRPN timestamp mapping. Compare the exact reversals at 39–45 against that source. This single reference audit can distinguish acquisition/forwarding artifacts from tracker-level instability and test whether the named body is the intended camera. No change to VO is justified by this discrepancy.

## Reproduction

Use activated moon_slam (Python 3.10.18). The full unittest run took 17.411 s with 164 discovered, 144 passed, 20 skipped for unavailable GTSAM, zero failures/errors. All six new tests passed, covering zero and known-axis motion, fractional boundaries, noncommuting composition, conjugacy, invalid support, and binary CDR decoding. The sensor analysis uses no OpenCV or GTSAM call.

```powershell
$v = 'C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1'
$p = "$v\spice_phase2_20261207"
$d = 'E:\SPICE-HL3'
python -m unittest discover -s tests -v
python -m tools.analyze_spice_raw_sensors --dataset $d --research $v --raw "$p\raw" --output "$p\replay"
python -m tools.plot_spice_sensors "$p\replay"
```

Use a fresh output name for each replay. Original results live under $p in raw/ (extraction.json, raw_marker.json, raw_imu.json, interval_transforms.json), analysis/ (summary.json with input hashes, pairs.csv, marker_steps.csv, comparison.png), and tests.log. The original extractor is retained for provenance only. Its inputs were --mcap "$d\trajectory_F\rosbag\trajectoryF_stereo.mcap" and --camera_manifest "$d\manifests\final_audit_20261030\verified_stereo_gt_associations.csv" with --output "$p\raw". No second extraction is required.
