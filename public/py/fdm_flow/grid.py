"""2D uniform staggered MAC (Marker-and-Cell) grid and solid masking."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MACGrid:
    """Uniform Cartesian MAC grid over [0, lx] x [0, ly].

    Index convention: array shape is always (ny, ...) so axis 0 is y (bottom
    to top: j=0 at y=0, j=ny-1 at y=ly) and axis 1 is x (left to right:
    i=0 at x=0, i=nx-1 at x=lx).

    Locations:
    - Pressure p and solid mask: cell centers (ny, nx)
    - Horizontal velocity u: vertical cell faces (ny, nx + 1)
    - Vertical velocity v: horizontal cell faces (ny + 1, nx)
    """

    nx: int
    ny: int
    lx: float = 1.0
    ly: float = 1.0
    solid: np.ndarray | None = None

    dx: float = field(init=False)
    dy: float = field(init=False)
    xc: np.ndarray = field(init=False)
    yc: np.ndarray = field(init=False)
    xu: np.ndarray = field(init=False)
    yu: np.ndarray = field(init=False)
    xv: np.ndarray = field(init=False)
    yv: np.ndarray = field(init=False)
    solid_mask: np.ndarray = field(init=False)
    fluid_mask: np.ndarray = field(init=False)
    u_active: np.ndarray = field(init=False)
    v_active: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4:
            raise ValueError("Grid resolution must be at least 4x4.")
        if self.lx <= 0.0 or self.ly <= 0.0:
            raise ValueError("Domain lengths lx and ly must be positive.")

        dx = float(self.lx) / self.nx
        dy = float(self.ly) / self.ny

        if self.solid is None:
            solid_mask = np.zeros((self.ny, self.nx), dtype=bool)
        else:
            solid_mask = np.asarray(self.solid, dtype=bool)
            if solid_mask.shape != (self.ny, self.nx):
                raise ValueError(
                    f"solid mask must have shape {(self.ny, self.nx)}, got {solid_mask.shape}."
                )

        fluid_mask = ~solid_mask

        # Interior active velocity faces strictly separate two fluid cells.
        u_active = np.zeros((self.ny, self.nx + 1), dtype=bool)
        u_active[:, 1:-1] = fluid_mask[:, :-1] & fluid_mask[:, 1:]

        v_active = np.zeros((self.ny + 1, self.nx), dtype=bool)
        v_active[1:-1, :] = fluid_mask[:-1, :] & fluid_mask[1:, :]

        object.__setattr__(self, "dx", dx)
        object.__setattr__(self, "dy", dy)
        object.__setattr__(self, "xc", (np.arange(self.nx) + 0.5) * dx)
        object.__setattr__(self, "yc", (np.arange(self.ny) + 0.5) * dy)
        object.__setattr__(self, "xu", np.arange(self.nx + 1) * dx)
        object.__setattr__(self, "yu", (np.arange(self.ny) + 0.5) * dy)
        object.__setattr__(self, "xv", (np.arange(self.nx) + 0.5) * dx)
        object.__setattr__(self, "yv", np.arange(self.ny + 1) * dy)
        object.__setattr__(self, "solid_mask", solid_mask)
        object.__setattr__(self, "fluid_mask", fluid_mask)
        object.__setattr__(self, "u_active", u_active)
        object.__setattr__(self, "v_active", v_active)

    def zeros_u(self) -> np.ndarray:
        return np.zeros((self.ny, self.nx + 1), dtype=np.float64)

    def zeros_v(self) -> np.ndarray:
        return np.zeros((self.ny + 1, self.nx), dtype=np.float64)

    def zeros_p(self) -> np.ndarray:
        return np.zeros((self.ny, self.nx), dtype=np.float64)
