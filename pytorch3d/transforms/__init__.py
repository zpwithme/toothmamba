import torch


def _normalize_quaternion(quaternions):
    return quaternions / quaternions.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def quaternion_to_matrix(quaternions):
    quaternions = _normalize_quaternion(quaternions)
    r, i, j, k = torch.unbind(quaternions, dim=-1)
    two_s = 2.0

    m00 = 1 - two_s * (j * j + k * k)
    m01 = two_s * (i * j - k * r)
    m02 = two_s * (i * k + j * r)
    m10 = two_s * (i * j + k * r)
    m11 = 1 - two_s * (i * i + k * k)
    m12 = two_s * (j * k - i * r)
    m20 = two_s * (i * k - j * r)
    m21 = two_s * (j * k + i * r)
    m22 = 1 - two_s * (i * i + j * j)

    return torch.stack((m00, m01, m02, m10, m11, m12, m20, m21, m22), dim=-1).reshape(
        quaternions.shape[:-1] + (3, 3)
    )


def matrix_to_quaternion(matrix):
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"matrix must have shape (...,3,3), got {tuple(matrix.shape)}")
    m00 = matrix[..., 0, 0]
    m01 = matrix[..., 0, 1]
    m02 = matrix[..., 0, 2]
    m10 = matrix[..., 1, 0]
    m11 = matrix[..., 1, 1]
    m12 = matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]
    m21 = matrix[..., 2, 1]
    m22 = matrix[..., 2, 2]

    qw = 0.5 * torch.sqrt((1 + m00 + m11 + m22).clamp(min=0))
    qx = 0.5 * torch.sqrt((1 + m00 - m11 - m22).clamp(min=0)) * torch.sign(m21 - m12 + 1e-8)
    qy = 0.5 * torch.sqrt((1 - m00 + m11 - m22).clamp(min=0)) * torch.sign(m02 - m20 + 1e-8)
    qz = 0.5 * torch.sqrt((1 - m00 - m11 + m22).clamp(min=0)) * torch.sign(m10 - m01 + 1e-8)
    return _normalize_quaternion(torch.stack((qw, qx, qy, qz), dim=-1))


def axis_angle_to_matrix(axis_angle):
    angle = axis_angle.norm(dim=-1, keepdim=True)
    axis = axis_angle / angle.clamp(min=1e-8)
    x, y, z = torch.unbind(axis, dim=-1)
    zeros = torch.zeros_like(x)
    k = torch.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=-1).reshape(axis.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device).expand(axis.shape[:-1] + (3, 3))
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    return eye + sin * k + (1 - cos) * torch.matmul(k, k)


def quaternion_to_axis_angle(quaternions):
    quaternions = _normalize_quaternion(quaternions)
    real = quaternions[..., :1]
    imag = quaternions[..., 1:]
    imag_norm = imag.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(imag_norm, real.clamp(min=-1.0, max=1.0))
    axis = imag / imag_norm.clamp(min=1e-8)
    return axis * angle


def matrix_to_axis_angle(matrix):
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


class Transform3d:
    def __init__(self, matrix=None, device=None, dtype=torch.float32):
        if matrix is None:
            matrix = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
        elif matrix.dim() == 2:
            matrix = matrix.unsqueeze(0)
        self.matrix = matrix

    def compose(self, *transforms):
        matrix = self.matrix
        for transform in transforms:
            other = transform.get_matrix().to(device=matrix.device, dtype=matrix.dtype)
            matrix = torch.matmul(matrix, other)
        return Transform3d(matrix=matrix)

    def get_matrix(self):
        return self.matrix

    def transform_points(self, points):
        squeeze = False
        if points.dim() == 2:
            points = points.unsqueeze(0)
            squeeze = True
        matrix = self.matrix.to(device=points.device, dtype=points.dtype)
        if matrix.shape[0] == 1 and points.shape[0] != 1:
            matrix = matrix.expand(points.shape[0], -1, -1)
        ones = torch.ones(*points.shape[:-1], 1, device=points.device, dtype=points.dtype)
        points_h = torch.cat((points, ones), dim=-1)
        transformed = torch.matmul(points_h, matrix)[..., :3]
        return transformed.squeeze(0) if squeeze else transformed


class Translate(Transform3d):
    def __init__(self, translation):
        if translation.dim() == 1:
            translation = translation.unsqueeze(0)
        matrix = torch.eye(4, device=translation.device, dtype=translation.dtype).unsqueeze(0).repeat(
            translation.shape[0], 1, 1
        )
        matrix[:, 3, :3] = translation
        super().__init__(matrix=matrix)


class Rotate(Transform3d):
    def __init__(self, rotation):
        if rotation.dim() == 2:
            rotation = rotation.unsqueeze(0)
        matrix = torch.eye(4, device=rotation.device, dtype=rotation.dtype).unsqueeze(0).repeat(rotation.shape[0], 1, 1)
        matrix[:, :3, :3] = rotation
        super().__init__(matrix=matrix)


__all__ = [
    "Transform3d",
    "Translate",
    "Rotate",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "matrix_to_quaternion",
    "quaternion_to_axis_angle",
    "quaternion_to_matrix",
]
