"""
ENHANCED 3D CORRESPONDENCE FINDER WITH COMPLETE STAGE 3 - 3-stage validator.
"""

import numpy as np
from typing import List, Tuple, Dict

from visual_slam.config import DatasetAdaptiveParameters


class Enhanced3DCorrespondenceFinder:
    """Enhanced 3D correspondence finder with complete 3-stage validation."""

    def __init__(self, adaptive_params: DatasetAdaptiveParameters, rigid_estimator=None,
                 retain_rejected=False):
        self.params = adaptive_params
        self.rigid_estimator = rigid_estimator
        self.filter_model = "rigid_consensus"
        self.retain_rejected = retain_rejected
        self.reset_gate()

    def reset_gate(self):
        self.last_rigid_summary = None
        self.pre_gate_count = 0
        self.rejected_population = None

    def find_3d_correspondences(self,
                              temporal_matches: List,
                              left_kp_t: List, left_desc_t: np.ndarray,
                              left_kp_t1: List, left_desc_t1: np.ndarray,
                              points_3d_t: List[np.ndarray], stereo_matches_t: List[Tuple[int, int]],
                              points_3d_t1: List[np.ndarray], stereo_matches_t1: List[Tuple[int, int]]) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
        """Enhanced 3D correspondence finding with complete 3-stage validation."""

        self.reset_gate()
        print(f"   Finding 3D correspondences...")
        print(f"      Temporal matches: {len(temporal_matches)}")
        print(f"      3D points t: {len(points_3d_t)}, t+1: {len(points_3d_t1)}")

        kp_to_3d_t = self._build_keypoint_to_3d_mapping(stereo_matches_t, points_3d_t)
        kp_to_3d_t1 = self._build_keypoint_to_3d_mapping(stereo_matches_t1, points_3d_t1)

        print(f"      3D mappings: t={len(kp_to_3d_t)}, t+1={len(kp_to_3d_t1)}")

        initial_correspondences = []
        correspondence_info = []

        for match_idx, match in enumerate(temporal_matches):
            left_idx_t = match.queryIdx
            left_idx_t1 = match.trainIdx

            if left_idx_t in kp_to_3d_t and left_idx_t1 in kp_to_3d_t1:
                point_3d_t = kp_to_3d_t[left_idx_t]
                point_3d_t1 = kp_to_3d_t1[left_idx_t1]

                if left_idx_t < len(left_kp_t) and left_idx_t1 < len(left_kp_t1):
                    kp_t = left_kp_t[left_idx_t]
                    kp_t1 = left_kp_t1[left_idx_t1]

                    corr_info = {
                        'match_idx': match_idx,
                        'match_distance': float(match.distance),
                        'kp_t_pt': kp_t.pt,
                        'kp_t1_pt': kp_t1.pt,
                        'left_idx_t': left_idx_t,
                        'left_idx_t1': left_idx_t1,
                        'descriptor_distance': float(match.distance)
                    }

                    initial_correspondences.append((point_3d_t, point_3d_t1))
                    correspondence_info.append(corr_info)

        print(f"      Initial correspondences: {len(initial_correspondences)}")

        if len(initial_correspondences) == 0:
            print("      No initial correspondences found, trying fallback methods...")
            fallback_result = self._descriptor_based_correspondence_fallback(
                temporal_matches, left_kp_t, left_desc_t, left_kp_t1, left_desc_t1,
                kp_to_3d_t, kp_to_3d_t1, points_3d_t, points_3d_t1
            )
            if fallback_result[0]:
                return fallback_result

            return self._spatial_proximity_correspondence_fallback(points_3d_t, points_3d_t1)

        validated_correspondences, validated_info = self._validate_correspondences_complete_3stage(
            initial_correspondences, correspondence_info, left_desc_t, left_desc_t1
        )

        if len(validated_correspondences) == 0:
            print("      No correspondences passed validation")
            # Rejected geometry must not be revived by a relaxed fallback.
            return [], [], []

        corresponding_3d_t = [corr[0] for corr in validated_correspondences]
        corresponding_3d_t1 = [corr[1] for corr in validated_correspondences]

        print(f"      Final correspondences: {len(corresponding_3d_t)}")

        return corresponding_3d_t, corresponding_3d_t1, validated_info

    def _build_keypoint_to_3d_mapping(self, stereo_matches: List[Tuple[int, int]],
                                     points_3d: List[np.ndarray]) -> Dict[int, np.ndarray]:
        """Build mapping from keypoint index to 3D point."""
        mapping = {}

        for i, (left_idx, right_idx) in enumerate(stereo_matches):
            if i < len(points_3d):
                mapping[left_idx] = points_3d[i]

        return mapping

    def _validate_correspondences_complete_3stage(self, correspondences: List[Tuple[np.ndarray, np.ndarray]],
                                                 correspondence_info: List[Dict],
                                                 left_desc_t: np.ndarray, left_desc_t1: np.ndarray) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict]]:
        """COMPLETE 3-stage validation of 3D correspondences."""

        if len(correspondences) == 0:
            return [], []

        print(f"         Starting 3-stage correspondence validation...")

        # ===== STAGE 1: SPATIAL VALIDATION =====
        spatial_threshold = float(self.params.get_param('correspondence_spatial_threshold_mm'))
        spatial_valid_indices = []
        spatial_distances = []

        for i in range(len(correspondences)):
            try:
                point_3d_t, point_3d_t1 = correspondences[i]
                pt1 = np.array(point_3d_t, dtype=np.float64)
                pt2 = np.array(point_3d_t1, dtype=np.float64)
                spatial_distance = float(np.linalg.norm(pt1 - pt2))
                spatial_distances.append(spatial_distance)

                if spatial_distance < spatial_threshold:
                    spatial_valid_indices.append(i)

            except Exception as e:
                spatial_distances.append(float('inf'))
                continue

        print(f"         Stage 1 (Spatial): {len(spatial_valid_indices)}/{len(correspondences)} passed")
        if spatial_distances:
            valid_distances = [d for d in spatial_distances if d != float('inf')]
            if valid_distances:
                print(f"         Spatial distances: min={min(valid_distances):.1f}, max={max(valid_distances):.1f}, mean={np.mean(valid_distances):.1f} mm")
                print(f"         Spatial threshold: {spatial_threshold:.1f} mm")

        if len(spatial_valid_indices) == 0:
            print(f"         ? All correspondences failed spatial validation - threshold too strict!")
            return [], []

        # ===== STAGE 2: DESCRIPTOR VALIDATION =====
        descriptor_threshold = self.params.get_param('correspondence_descriptor_threshold')
        descriptor_valid_indices = []
        descriptor_distances = []

        for i in spatial_valid_indices:
            info = correspondence_info[i]
            desc_distance = info.get('descriptor_distance', 0.5)
            descriptor_distances.append(desc_distance)

            try:
                desc_dist_scalar = float(desc_distance)
                if desc_dist_scalar < descriptor_threshold:
                    descriptor_valid_indices.append(i)
            except (TypeError, ValueError):
                print(f"         ?? Invalid descriptor distance at index {i}: {desc_distance}")
                continue

        print(f"         Stage 2 (Descriptor): {len(descriptor_valid_indices)}/{len(spatial_valid_indices)} passed")
        self.pre_gate_count = len(descriptor_valid_indices)
        if descriptor_distances:
            print(f"         Descriptor distances: min={min(descriptor_distances):.3f}, max={max(descriptor_distances):.3f}, mean={np.mean(descriptor_distances):.3f}")
            print(f"         Descriptor threshold: {descriptor_threshold:.3f}")

        if len(descriptor_valid_indices) == 0:
            print(f"         ?? All correspondences failed descriptor validation - using spatial-only validation")
            spatial_correspondences = [correspondences[i] for i in spatial_valid_indices]
            spatial_info = [correspondence_info[i] for i in spatial_valid_indices]
            return spatial_correspondences, spatial_info

        # ===== STAGE 3: RIGID-TRANSFORM CONSENSUS =====
        if len(descriptor_valid_indices) > 3:
            try:
                statistical_valid_indices = self._remove_statistical_outliers_by_indices(
                    correspondences, descriptor_valid_indices
                )
                print(f"         Stage 3 (Rigid consensus): {len(statistical_valid_indices)}/{len(descriptor_valid_indices)} passed")

                if len(statistical_valid_indices) > 0:
                    final_correspondences = [correspondences[i] for i in statistical_valid_indices]
                    final_info = [correspondence_info[i] for i in statistical_valid_indices]
                    return final_correspondences, final_info
                # Only an explicit consensus rejection qualifies. Invalid input,
                # degeneracy, exceptions and earlier-stage losses stay rejected.
                if self.retain_rejected and (self.last_rigid_summary or {}).get('status') == 'rejected_estimate':
                    self.rejected_population = (
                        [correspondences[i][0] for i in descriptor_valid_indices],
                        [correspondence_info[i] for i in descriptor_valid_indices])
                return [], []
            except (ValueError, TypeError, np.linalg.LinAlgError):
                return [], []
        else:
            print(f"         Stage 3 (Statistical): Skipped - insufficient correspondences ({len(descriptor_valid_indices)} < 4)")

        # Return descriptor validation results
        descriptor_correspondences = [correspondences[i] for i in descriptor_valid_indices]
        descriptor_info = [correspondence_info[i] for i in descriptor_valid_indices]
        return descriptor_correspondences, descriptor_info

    def _remove_statistical_outliers_by_indices(self, correspondences, valid_indices):
        """Filter by a common rigid transform, not by similarity of raw motion.

        The injected estimator uses the existing metric RANSAC threshold and
        success contract. A rigid scene has d_i=(R-I)X_i+t: d_i need not have
        equal magnitudes or directions. The historical method name is retained
        for callers, but neither the MAD gate nor the direction gate remains.
        """
        if self.rigid_estimator is None:
            raise ValueError('A validated rigid-consensus estimator is required')
        source = np.asarray([correspondences[i][0] for i in valid_indices])
        target = np.asarray([correspondences[i][1] for i in valid_indices])
        _, _, summary = self.rigid_estimator(source, target)
        self.last_rigid_summary = summary
        if summary.get('status') != 'success':
            return []
        indices = summary.get('inlier_indices', [])
        if any(i < 0 or i >= len(valid_indices) for i in indices):
            raise ValueError('Invalid consensus indices')
        return [valid_indices[i] for i in indices]

    def _descriptor_based_correspondence_fallback(self, temporal_matches: List,
                                                left_kp_t: List, left_desc_t: np.ndarray,
                                                left_kp_t1: List, left_desc_t1: np.ndarray,
                                                kp_to_3d_t: Dict, kp_to_3d_t1: Dict,
                                                points_3d_t: List, points_3d_t1: List) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
        """Enhanced fallback using descriptor similarity."""
        print("      Trying descriptor-based correspondence fallback...")

        try:
            corresponding_3d_t = []
            corresponding_3d_t1 = []
            info_list = []

            valid_kp_indices_t = list(kp_to_3d_t.keys())
            valid_kp_indices_t1 = list(kp_to_3d_t1.keys())

            if len(valid_kp_indices_t) == 0 or len(valid_kp_indices_t1) == 0:
                return [], [], []

            if (max(valid_kp_indices_t) >= len(left_desc_t) or
                max(valid_kp_indices_t1) >= len(left_desc_t1)):
                return [], [], []

            # Use working spatial threshold
            max_spatial_distance = self.params.get_param('correspondence_spatial_threshold_mm') * 2.0

            for match in temporal_matches[:50]:
                try:
                    left_idx_t = match.queryIdx
                    left_idx_t1 = match.trainIdx

                    if left_idx_t in kp_to_3d_t and left_idx_t1 in kp_to_3d_t1:
                        point_3d_t = kp_to_3d_t[left_idx_t]
                        point_3d_t1 = kp_to_3d_t1[left_idx_t1]

                        spatial_dist = float(np.linalg.norm(point_3d_t - point_3d_t1))
                        if spatial_dist < max_spatial_distance:
                            corresponding_3d_t.append(point_3d_t)
                            corresponding_3d_t1.append(point_3d_t1)
                            info_list.append({
                                'match_distance': float(match.distance),
                                'spatial_distance': spatial_dist,
                                'descriptor_fallback': True
                            })

                except Exception as e:
                    continue

            print(f"      Descriptor fallback found: {len(corresponding_3d_t)} correspondences")
            return corresponding_3d_t, corresponding_3d_t1, info_list

        except Exception as e:
            print(f"      Descriptor fallback failed: {e}")
            return [], [], []

    def _spatial_proximity_correspondence_fallback(self, points_3d_t: List, points_3d_t1: List) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
        """Final fallback using pure spatial proximity."""
        print("      Trying spatial proximity correspondence fallback...")

        try:
            if len(points_3d_t) == 0 or len(points_3d_t1) == 0:
                return [], [], []

            corresponding_3d_t = []
            corresponding_3d_t1 = []
            info_list = []

            max_points = min(50, len(points_3d_t), len(points_3d_t1))
            max_distance = self.params.get_param('correspondence_spatial_threshold_mm') * 3.0

            for i in range(max_points):
                try:
                    point_t = points_3d_t[i]
                    min_distance = float('inf')
                    best_match_idx = -1

                    for j in range(max_points):
                        point_t1 = points_3d_t1[j]
                        distance = float(np.linalg.norm(point_t - point_t1))

                        if distance < min_distance:
                            min_distance = distance
                            best_match_idx = j

                    if best_match_idx >= 0 and min_distance < max_distance:
                        corresponding_3d_t.append(point_t)
                        corresponding_3d_t1.append(points_3d_t1[best_match_idx])
                        info_list.append({
                            'spatial_distance': min_distance,
                            'spatial_fallback': True
                        })

                        if len(corresponding_3d_t) >= 10:
                            break

                except Exception as e:
                    continue

            print(f"      Spatial fallback found: {len(corresponding_3d_t)} correspondences")
            return corresponding_3d_t, corresponding_3d_t1, info_list

        except Exception as e:
            print(f"      Spatial fallback failed: {e}")
            return [], [], []

    def _relaxed_correspondence_finding(self, temporal_matches: List,
                                      kp_to_3d_t: Dict, kp_to_3d_t1: Dict,
                                      left_kp_t: List, left_kp_t1: List) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
        """Super relaxed correspondence finding as fallback."""
        print("      Applying super-relaxed correspondence finding...")

        super_relaxed_spatial_threshold = self.params.get_param('correspondence_spatial_threshold_mm') * 5.0
        super_relaxed_descriptor_threshold = self.params.get_param('correspondence_descriptor_threshold') * 2.0

        corresponding_3d_t = []
        corresponding_3d_t1 = []
        info_list = []

        for match in temporal_matches:
            left_idx_t = match.queryIdx
            left_idx_t1 = match.trainIdx

            if left_idx_t in kp_to_3d_t and left_idx_t1 in kp_to_3d_t1:
                point_3d_t = kp_to_3d_t[left_idx_t]
                point_3d_t1 = kp_to_3d_t1[left_idx_t1]

                spatial_distance = np.linalg.norm(point_3d_t - point_3d_t1)
                spatial_ok = spatial_distance < super_relaxed_spatial_threshold
                descriptor_ok = match.distance < super_relaxed_descriptor_threshold

                if spatial_ok and descriptor_ok:
                    corresponding_3d_t.append(point_3d_t)
                    corresponding_3d_t1.append(point_3d_t1)
                    info_list.append({
                        'match_distance': match.distance,
                        'spatial_distance': spatial_distance,
                        'relaxed': True
                    })

        print(f"      Super-relaxed correspondences: {len(corresponding_3d_t)}")

        return corresponding_3d_t, corresponding_3d_t1, info_list
