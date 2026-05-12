import abc
import copy
import math

import numpy as np
import torch
from multidim_indexing import torch_view


def get_divisible_range_by_resolution(resolution, range_per_dim):
    temp_range = []
    for low, high in range_per_dim:
        span = high - low
        span = round(span / resolution)
        temp_range.append((low, low + span * resolution))
    return temp_range


def get_coordinates_and_points_in_grid(resolution, range_per_dim, dtype=torch.float, device='cpu', get_points=True):
    coords = [torch.arange(low, high + 0.9 * resolution, resolution, dtype=dtype, device=device) for low, high in
              range_per_dim]
    pts = torch.cartesian_prod(*coords) if get_points else None
    return coords, pts


def get_coordinates_and_points_in_grid_batched(resolution, range_per_dim, batch_size, dtype=torch.float, device='cpu'):
    coords = [torch.arange(low, high + 0.9 * resolution, resolution, dtype=dtype, device=device) for low, high in
              range_per_dim]
    total_pts = math.prod(len(c) for c in coords)
    grid_indices = torch.cartesian_prod(*coords)
    for start in range(0, total_pts, batch_size):
        end = min(start + batch_size, total_pts)
        batch_pts = grid_indices[start:end]
        yield coords, batch_pts


class Voxels(abc.ABC):
    @abc.abstractmethod
    def get_known_pos_and_values(self):
        """Return the position (N x 3) and values (N) of known voxels"""

    @abc.abstractmethod
    def __getitem__(self, pts):
        """Return the values (N) at the positions (N x 3)"""

    @abc.abstractmethod
    def __setitem__(self, pts, value):
        """Set the values (N) at the positions (N x 3)"""


class VoxelGrid(Voxels):
    def __init__(self, resolution, range_per_dim, dtype=torch.float, device='cpu'):
        self.resolution = resolution
        self.invalid_val = 0
        self.dtype = dtype
        self.device = device
        self._create_voxels(resolution, range_per_dim)

    def _create_voxels(self, resolution, range_per_dim):
        self.range_per_dim = get_divisible_range_by_resolution(resolution, range_per_dim)
        self.coords, self.pts = get_coordinates_and_points_in_grid(resolution, self.range_per_dim, device=self.device)
        self._data = torch.zeros([len(coord) for coord in self.coords], dtype=self.dtype, device=self.device)
        self.voxels = torch_view.TorchMultidimView(self._data, self.range_per_dim, invalid_value=self.invalid_val)
        self.range_per_dim = np.array(self.range_per_dim)

    def get_known_pos_and_values(self):
        known = self.voxels.raw_data != self.invalid_val
        indices = known.nonzero()
        pos = self.voxels.ensure_value_key(indices)
        val = self.voxels.raw_data[indices]
        return pos, val

    def resize_to_fit(self):
        """Resize voxel grid to fit to the known points"""
        known_pos, known_val = self.get_known_pos_and_values()
        if known_pos.numel() == 0:
            return
        min_pos = known_pos.min(dim=0).values
        max_pos = known_pos.max(dim=0).values
        range_per_dim = copy.deepcopy(self.range_per_dim)
        for dim in range(len(min_pos)):
            range_per_dim[dim] = (min_pos[dim].item() - self.resolution, max_pos[dim].item() + self.resolution)
        self._create_voxels(self.resolution, range_per_dim)
        self.__setitem__(known_pos, known_val)

    def get_voxel_values(self):
        """Get the raw value of the voxels without any coordinate information"""
        return self._data

    def get_voxel_center_points(self):
        return self.pts

    def __getitem__(self, pts):
        return self.voxels[pts]

    def __setitem__(self, pts, value):
        self.voxels[pts] = value


class ExpandingVoxelGrid(VoxelGrid):
    def __setitem__(self, pts, value):
        if pts.numel() > 0:
            min_pos = pts.min(dim=0).values
            max_pos = pts.max(dim=0).values
            range_per_dim = copy.deepcopy(self.range_per_dim)
            for dim in range(len(min_pos)):
                over = (max_pos[dim] - self.range_per_dim[dim][1]).item()
                under = (self.range_per_dim[dim][0] - min_pos[dim]).item()
                if over > 0:
                    range_per_dim[dim][1] += math.ceil(over / self.resolution) * self.resolution
                if under > 0:
                    range_per_dim[dim][0] -= math.ceil(under / self.resolution) * self.resolution
            if not np.allclose(range_per_dim, self.range_per_dim):
                known_pos, known_values = self.get_known_pos_and_values()
                self._create_voxels(self.resolution, range_per_dim)
                super().__setitem__(known_pos, known_values)

        return super().__setitem__(pts, value)


class VoxelSet(Voxels):
    def __init__(self, positions, values):
        self.positions = positions
        self.values = values

    def __getitem__(self, pts):
        raise RuntimeError("Cannot get arbitrary points on a voxel set")

    def __setitem__(self, pts, value):
        self.positions = torch.cat((self.positions, pts.view(-1, self.positions.shape[-1])), dim=0)
        self.values = torch.cat((self.values, value))

    def get_known_pos_and_values(self):
        return self.positions, self.values


def bounds_contain_another_bounds(outer_bounds: np.array, inner_bounds: np.array):
    """Return whether outer_bounds contains inner_bounds"""
    return np.all(outer_bounds[:, 0] <= inner_bounds[:, 0]) and np.all(outer_bounds[:, 1] >= inner_bounds[:, 1])


def voxel_down_sample(points, resolution, range_per_dim=None, ignore_flat_dim=False):
    """
    Down sample point clouds to the center of a voxel grid with a given resolution.
    """
    if points.shape[0] == 0:
        return points
    data_bounds = np.stack((points.min(dim=0)[0].cpu().numpy() - resolution * 2,
                            points.max(dim=0)[0].cpu().numpy() + resolution * 2)).T
    if range_per_dim is None or bounds_contain_another_bounds(range_per_dim, data_bounds):
        range_per_dim = data_bounds

    flat_z = ignore_flat_dim and range_per_dim[-1][0] == range_per_dim[-1][1]
    flat_z_val = range_per_dim[-1][0]
    if flat_z:
        range_per_dim = range_per_dim[:-1]
        points = points[..., :-1]

    device = points.device
    voxel = VoxelGrid(resolution, range_per_dim, device=device, dtype=torch.bool)
    voxel[points] = 1
    pts, _ = voxel.get_known_pos_and_values()

    if flat_z:
        pts = torch.cat((pts, torch.ones((pts.shape[0], 1), device=device) * flat_z_val), dim=-1)
    return pts