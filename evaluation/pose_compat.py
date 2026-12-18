"""Repair stale Rosetta chain metadata after a terminal residue is discarded.

PyRosetta 2026.29 can retain the FoldTree jump and terminal residue variants
but lose a Conformation chain ending when a leading residue lacks its N atom.
InterfaceAnalyzerMover then receives contradictory chain partitions and can
segfault. Only restore a chain ending already supported by all three signals:
the PDB chain letters, FoldTree cutpoint, and terminal residue variants.
No atoms, coordinates, residue types, FoldTree edges or energies are changed.
"""
import pyrosetta


def repair_chain_endings(pose):
    repaired = []
    pdb = pose.pdb_info()
    if pdb is None:
        return repaired
    for index in range(1, pose.total_residue()):
        if pdb.chain(index) == pdb.chain(index + 1):
            continue
        if pose.chain(index) != pose.chain(index + 1):
            continue
        if not (pose.fold_tree().is_cutpoint(index)
                and pose.residue(index).is_upper_terminus()
                and pose.residue(index + 1).is_lower_terminus()):
            raise RuntimeError(f'Inconsistent chain boundary at pose residue {index}; '
                               'automatic metadata repair is not supported')
        pose.conformation().insert_chain_ending(index)
        repaired.append(index)
    return repaired


def pose_from_pdb(path):
    pose = pyrosetta.pose_from_pdb(str(path))
    repair_chain_endings(pose)
    return pose
