# Phase 3B coordinate and execution contract

Notation: `^A T_B` maps column coordinates in B into A. All SE(3)
translations are metres. CAHV centres and triangulated points are millimetres.
The authoritative implementation is the `visual_slam` package, particularly
`ImprovedVisualSLAM.process_frame_pair`. The monolithic implementation is
historical and has not received these fixes. The controlled experiment entry
point is `tools/run_vo_intervals.py`; the three analysis entry points also use
the modular implementation with pure VO settings.

## Mathematical frames

| Symbol | Meaning | Evidence / limitation |
|---|---|---|
| F | Moving reference in which the supplied stereo CAHV C/A/H/V are expressed | Defined by the calibration, not automatically body or world |
| C_L, C_R | Left/right optical frame: x right, y down, z forward | Recovered from all CAHV axes, including image roll and skew |
| B | Rover body | Dataset publication: x forward, y right, z down |
| W | Ground-truth reference | Authors identify GT as body-to-world; exact local physical mounting remains unverified |
| S | Each VO segment's own reference | Defaults to the tracked frame at segment start; an explicitly supplied initial pose may choose another reference |

For a CAHV camera with n=||A||, set z=A/n, h=H/n, v=V/n,
cx=h.z, cy=v.z, fy=||v-cy*z||, y=(v-cy*z)/fy, x=y cross z.
Then fx=h.x and skew=h.y. `K=[[fx,skew,cx],[0,fy,cy],[0,0,1]]`.
`E=^F T_CL` has rotation columns [x,y,z], translation C/1000.
This yields exactly the original CAHV projection and is invariant to positive
common scaling of A,H,V. Reflected or degenerate pixel axes are rejected.
The right optical pose is derived independently, using the same F.

Kabsch fits `P=^F_next T_F_prev`: X_next=P X_prev. Its returned translation is
metres despite millimetre input points. The integration increment is `inv(P)`.
OpenCV PnP fits `P=^CL_next T_F_prev`, because the object points are in F_prev.
The PnP wrapper returns `D_F=inv(P) inv(E)=^F_prev T_F_next`. Simply inverting
PnP is insufficient for a noncanonical CAHV frame; a stationary camera would
otherwise appear to move by E. OpenCV's pinhole solver assumes zero skew, so
pixels are de-skewed before solving and skew is restored for residual reporting.

Default tracked-frame increment:
`D_C=inv(E) D_F E`. Default stored pose: `^S T_CL`, initially identity.

If an explicitly supplied mounting `M=^B T_CL` is available, define
`G=M inv(E)=^B T_F`. Then `D_B=G D_F inv(G)` and store `^S T_B`.
For G=[R,p], the converted translation is `R*t + p - R_delta*p`.
The final term is the lever-arm compensation; rotating t alone omits it.

For either output frame O, update `^S T_O_next = ^S T_O_prev D_O`.
Right multiplication and Kabsch inversion are preserved. Public result
`translation`, `rotation`, magnitudes and `transformation_matrix` now all
describe D_O; `pose_comparison` retains raw Kabsch P and the PnP wrapper's D_F.
`pose_frame` and `motion_convention` identify the public representation.

On rejected motion no increment is integrated. The next accepted pair starts
an independent identity-anchored segment. `pose_records` carries real image
IDs/timestamps and segment IDs. `trajectory` is only the connected initial
prefix, for compatibility. No relative error may cross a gap.

## Dataset evidence and unresolved physical calibration

Sources:

- [LuSNAR paper, coordinate frames and installation](https://arxiv.org/html/2407.06512v3).
- [Author clarification: GT is Body2world](https://github.com/zqyu9/LuSNAR-dataset/issues/1).
- [Published ORB-SLAM configuration and frame discussion](https://github.com/zqyu9/LuSNAR-dataset/issues/6).
- [Focal length, principal point and depth units](https://github.com/zqyu9/LuSNAR-dataset/issues/4).

The paper and issue 1 describe left camera body position (1,-0.155,-1.5) m,
right position (1,+0.155,-1.5) m and -20 degree pitch. A candidate derived
rotation is Ry(-20deg) * [[0,0,1],[1,0,0],[0,1,0]]. This is a documented
candidate, NOT installed calibration or a trajectory-fitted correction.

Issue 6's matrix labelled Tbc has the transpose of that candidate rotation
and translation approximately (0.155,-0.251559,-0.573338) m, inconsistent with
the stated mount. Its RIGHT.P baseline term also implies 1 m while its bf/fx
implies 0.31 m. These cannot be silently combined into an authoritative mount.

Local gt.txt declares p_RS_R and quaternion w,x,y,z columns. It is byte-identical
to the GT in the locally downloaded Moon_1 archive, and local Hugging Face
metadata identifies the download revision. No simulator settings or complete
mounting configuration were found in that archive. The author's Body2world
statement is strong evidence of intended GT direction, but it does not resolve
the inconsistent mounting or prove the exact local simulator configuration.
The published file layout also differs from this local export.

Controlled runs use f=610.17784 px, cx=cy=512 px, zero distortion, a 310 mm
baseline, canonical left CAHV and right centre (310,0,0) mm. These are recorded
nominal intrinsics/baseline supported by the published configuration. They do
not identify the rover mount. Images and GT remain read-only.

## Evaluation boundaries

Default VO is camera-origin, while GT is body-origin. Camera/body ATE,
translational RPE, rotational RPE, heading error, and a common ground-plane
overlay are unavailable until the local mount is verified. A rigid position
alignment cannot remove a rotation-dependent lever arm. No Sim(3) fitting or
GT input to online VO is permitted.

Defensible diagnostics are each trajectory's own-origin accumulated path and
endpoint displacement, per-step translation magnitudes, tracking/association
counts, and relative rotation ANGLES. Rotation angle is invariant under fixed
mounting conjugation; angle difference is not full rotational RPE. Translation
path ratios across different physical origins are descriptive, not metric
scale-error measurements. Ground-plane axes for the optical reference are not
known from intrinsic calibration alone.

Baseline and corrected poses may be compared in a common optical basis using
the exact baseline source matrix Q=[[0,0,1],[0,1,0],[-1,0,0]]. Transform baseline
poses by inv(Q) T Q, embedding Q in SE(3). This reverses a known software basis
change, without fitting anything to GT. It is not a physical mounting claim.

## Backend and memory contracts

`triangulation_backend='manual'` is explicit and independent of GTSAM import.
`'gtsam'` requires GTSAM and never silently falls back to manual on failure.
`use_gtsam` controls the graph wrapper separately. Primary comparisons disable
both loop closure and graph optimization and run in the unchanged Python 3.10
environment. Isolated GTSAM numerical tests use the separate Python 3.11 env.

Analysis entry points stream image pairs through `iter_consecutive_pairs` and
retain compact evaluation attempts. The list-returning loader method remains
for compatibility. Storage still grows with pose/diagnostic count; image memory
is bounded rather than retaining the whole sequence. The interval runner also
streams four images per pair and disables image-visualization writes equally
for both implementations.

## Next calibration evidence required

Obtain the simulator settings and GT export script for this exact download:
body origin definition, complete left/right camera positions and rotations,
rotation order/active-passive meaning, image rectification, and world-axis
definition. Validate the fixed mount against calibration/projection or simulator
geometry, not trajectory fitting. Only then convert GT with
`^W T_CL = ^W T_B ^B T_CL`, initialize a common reference consistently, and
enable raw plus SE(3)-aligned accuracy metrics per connected segment.
