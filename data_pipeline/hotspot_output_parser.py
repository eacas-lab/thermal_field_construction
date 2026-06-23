"""
Parse HotSpot output files into numpy arrays for comparison with DNF results.

Handles:
  - .steady files → per-block steady-state temperatures
  - .grid.steady files (split by layer) → 2D temperature grids
  - .ttrace files → transient per-block temperatures
  - .grid.ttrace files → transient grid temperatures
"""

from pathlib import Path

import numpy as np


class HotSpotOutputParser:
    """Parse HotSpot temperature outputs into numpy arrays."""

    def __init__(self, outputs_dir):
        self.outputs_dir = Path(outputs_dir)

    def parse_grid_steady(self, filename, Nx=64, Ny=64):
        """
        Parse a grid steady-state file (single layer).

        Format: "index    temperature" per line, Nx*Ny lines total.

        HotSpot grid convention:
          - Row index = y-direction, INVERTED (row 0 = top of chip = y_max)
          - Column index = x-direction (col 0 = left = x_min)
          - Linear index = row * Ncols + col

        We return the data in (x, y) indexing with y=0 at bottom:
          T[ix, iy] = temperature at (x = ix*dx, y = iy*dy)

        Returns: 2D numpy array of shape (Nx, Ny) in physical (x,y) coordinates
        """
        filepath = self.outputs_dir / filename
        data = np.loadtxt(filepath, usecols=1)

        n_rows, n_cols = Ny, Nx  # HotSpot: rows=y, cols=x
        if len(data) != n_rows * n_cols:
            raise ValueError(
                f"Expected {n_rows*n_cols} values, got {len(data)}. "
                f"Check grid dimensions."
            )

        # Reshape into (row=y_flipped, col=x) then convert to (x, y) with y=0 at bottom
        T_rowcol = data.reshape(n_rows, n_cols)  # T[row, col] where row 0 = y_max
        T_rowcol_flipped = T_rowcol[::-1, :]  # flip rows so row 0 = y_min (bottom)
        T_grid = T_rowcol_flipped.T  # transpose to get T[x, y] = T[col, row]

        return T_grid

    def parse_block_steady(self, filename):
        """
        Parse a per-block steady-state file.

        Format: "block_name    temperature" per line.
        Returns: dict of {block_name: temperature}
        """
        filepath = self.outputs_dir / filename
        temps = {}

        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) == 2:
                    temps[parts[0]] = float(parts[1])

        return temps

    def parse_block_transient(self, filename):
        """
        Parse a per-block transient trace file.

        Format: First line is header with block names (tab-separated).
        Subsequent lines: temperatures per block per timestep.

        Returns: (block_names, T_array) where T_array is (n_timesteps, n_blocks)
        """
        filepath = self.outputs_dir / filename

        with open(filepath, 'r') as f:
            header = f.readline().strip().split('\t')
            data = []
            for line in f:
                line = line.strip()
                if line:
                    values = [float(v) for v in line.split('\t')]
                    data.append(values)

        return header, np.array(data)

    def parse_grid_transient(self, filename, Nx=64, Ny=64):
        """
        Parse a grid transient file.

        Format: Each timestep has Nx*Ny lines of "index temperature",
        separated by blank lines or markers.

        Returns: 3D numpy array of shape (n_timesteps, Nx, Ny)
        """
        filepath = self.outputs_dir / filename
        all_data = []
        current_step = []

        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    if current_step:
                        all_data.append(current_step)
                        current_step = []
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        current_step.append(float(parts[1]))
                    except ValueError:
                        if current_step:
                            all_data.append(current_step)
                            current_step = []

        if current_step:
            all_data.append(current_step)

        n_cells = Nx * Ny
        timesteps = []
        for step_data in all_data:
            if len(step_data) == n_cells:
                timesteps.append(np.array(step_data).reshape(Nx, Ny))

        if not timesteps:
            # Try reading as a single flat file with all timesteps concatenated
            data = np.loadtxt(filepath, usecols=1)
            n_steps = len(data) // n_cells
            if n_steps * n_cells == len(data):
                timesteps = [data[i*n_cells:(i+1)*n_cells].reshape(Nx, Ny) for i in range(n_steps)]

        return np.array(timesteps)

    def get_silicon_layer_steady(self, grid_steady_prefix='gcc_layer0.grid.steady', Nx=64, Ny=64):
        """Convenience: get the silicon layer (layer 0) steady-state grid."""
        return self.parse_grid_steady(grid_steady_prefix, Nx, Ny)
