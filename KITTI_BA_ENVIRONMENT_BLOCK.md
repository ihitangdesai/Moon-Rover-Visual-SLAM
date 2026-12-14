# KITTI local SLAM runtime qualification · BLOCKED

Base b150334, branch codex/kitti-ba-integration. Stopped at the requested Smart App Control boundary. No production edits, observation-interface changes, application test executions or KITTI experiments. No change to either existing environment or to security settings.

One new environment was created at C:\Users\ihita\anaconda3\envs\moon-kitti-ba. The existing micromamba dry run reported a missing cached GTSAM sample file, so installation used a fresh package cache at C:\Users\ihita\ba_research_cache_v1. The specification was locked before installation. All 114 installed conda records matched the locked conda-forge URLs and SHA256 metadata, with no conda OpenCV distribution. The GTSAM archive hash matched the pre-existing standalone build. The official PyPI opencv-contrib-python 4.12.0.88 Windows amd64 wheel was verified against PyPI SHA256 62c20c14fdd794c9d0fbc780b3d52a74bc967d205664d25b3906951abedc9f65 and installed from the local file with hash enforcement and dependency installation disabled. NumPy 2.2.6 satisfies the declared constraints of both OpenCV and GTSAM.

|Installed package|Version / build|
|---|---|
|Python|3.11.18 hb12b558_0_cpython|
|NumPy|2.2.6 py311h5e411d1_0|
|SciPy|1.17.1 py311h9c22a71_1|
|GTSAM|4.3.0 np2py311hb224945_1|
|OpenCV contrib|4.12.0.88 cp37-abi3-win_amd64|
|scikit-learn|1.9.1 np2py311hc58f203_2|

The probe reached the project import after importing numpy, cv2, cv2.xfeatures2d, scipy and gtsam in one Python process. The package initializer imports place_recognition, which imports sklearn.cluster.DBSCAN. The cluster package also imports HDBSCAN, whose compiled _linkage extension failed Windows application control. This happens without requesting place recognition. Import order reversal, numerical interoperability, SIFT/FLANN, PnP and GTSAM projection checks were not reached. Installed versions are package evidence only.

- Code Integrity 3077 and 3033, 14 December 2026 at 22:24:32 (Windows log). SmartAppControlState On. Policy {0283ac0f-fff1-49ae-ada1-8a933130cad6}.
- C:\Users\ihita\anaconda3\envs\moon-kitti-ba\Lib\site-packages\sklearn\cluster\_hdbscan\_linkage.cp311-win_amd64.pyd
- 81,408 bytes, Authenticode NotSigned. SHA256 e6361cee3b164805e572acdb08adb1311a5349bdacca1362309414a681b4dadd matches the installed package's file record.
- [Conda-forge package](https://conda.anaconda.org/conda-forge/win-64/scikit-learn-1.9.1-np2py311hc58f203_2.conda) SHA256 0e40c7f3f95300235db5c4cff55626e15d2afa23ee3a16102075184b5a44523c. Integrity does not establish Windows trust.

[Microsoft's FAQ](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions) explains the absence of per-app exceptions and recommends publisher signing. Seek a trusted publisher-signed CPython 3.11 Windows distribution with verified native dependencies, or use a separately authorized research host with an approved scientific stack. No replacement was downloaded or qualified. No individual binary patch, import workaround, exception or policy change was attempted.

Evidence directory `C:\Users\ihita\.codex\visualizations\2026\10\26\01a17a40-6737-72e1-8280-1a7ebd0d08c1\kit04_ba_integration_v1`. solve.json, conda-lock.txt, opencv.json, wheel-lock.txt, create.json, pip.log, cv-first.log and block.log document the setup and failed import. installed.json, checkpoint.json and SHA256SUMS.txt preserve local provenance. The command recorded was `python -B -m tools.kitti_ba_probe cv-first` in the new environment. Requalification requires the security issue to be resolved first.

The previously observed missing recovery tracks remain unresolved. No smoke protocol was activated. The 20 previously skipped GTSAM-dependent tests remain unverified in the application. Zero KITTI pairs processed. No basis for a BA accuracy or convergence claim.
