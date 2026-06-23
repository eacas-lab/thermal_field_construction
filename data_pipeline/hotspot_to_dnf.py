"""
Convert HotSpot input files (floorplan, config, power trace, materials)
into numpy arrays suitable for the DNF solver.

Reads:
  - .flp file → chip dimensions (Lx, Ly) and block positions
  - .config file → thermal properties, grid resolution, BCs
  - .materials file → material-specific k and ρcₚ
  - .ptrace file → block-level power → grid-level power map Q(x,y)
"""

import re
from pathlib import Path

import numpy as np


class HotSpotToDNF:
    """Converts HotSpot inputs into DNF-ready numpy arrays."""

    def __init__(self, example_dir):
        self.example_dir = Path(example_dir)
        self.config = {}
        self.materials = {}
        self.blocks = []
        self.block_names = []

    def load_all(self, config_file='example.config', flp_file=None, ptrace_file=None,
                 materials_file='example.materials'):
        """Load all input files and compute derived quantities."""
        self.parse_materials(self.example_dir / materials_file)
        self.parse_config(self.example_dir / config_file)
        if flp_file:
            self.parse_floorplan(self.example_dir / flp_file)
        if ptrace_file:
            self.parse_ptrace(self.example_dir / ptrace_file)

    def parse_config(self, config_path):
        """Parse HotSpot .config file into a dict of parameters."""
        config = {}
        with open(config_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                match = re.match(r'-(\w+)\s+(.+)', line)
                if match:
                    key, value = match.group(1), match.group(2).strip()
                    try:
                        config[key] = float(value)
                    except ValueError:
                        config[key] = value
        self.config = config
        return config

    def parse_materials(self, materials_path):
        """Parse .materials file to get material properties."""
        materials = {}
        with open(materials_path, 'r') as f:
            lines = [l.strip() for l in f if l.strip() and not l.strip().startswith('#')]

        i = 0
        while i < len(lines):
            if i + 2 < len(lines):
                name = lines[i]
                mat_type = lines[i + 1]
                k = float(lines[i + 2])
                rho_cp = float(lines[i + 3]) if i + 3 < len(lines) and mat_type == 'solid' else None

                if mat_type == 'solid':
                    materials[name] = {'type': mat_type, 'k': k, 'rho_cp': rho_cp}
                    i += 4
                else:
                    visc = float(lines[i + 4]) if i + 4 < len(lines) else None
                    materials[name] = {'type': mat_type, 'k': k, 'rho_cp': float(lines[i + 3]), 'viscosity': visc}
                    i += 5
            else:
                break

        self.materials = materials
        return materials

    def parse_floorplan(self, flp_path):
        """Parse .flp file to get block names, dimensions, positions."""
        blocks = []
        block_names = []

        with open(flp_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t')
                if len(parts) >= 5:
                    name = parts[0]
                    width = float(parts[1])
                    height = float(parts[2])
                    left_x = float(parts[3])
                    bottom_y = float(parts[4])
                    blocks.append({
                        'name': name,
                        'width': width,
                        'height': height,
                        'left_x': left_x,
                        'bottom_y': bottom_y,
                        'area': width * height,
                    })
                    block_names.append(name)

        self.blocks = blocks
        self.block_names = block_names
        return blocks

    def parse_ptrace(self, ptrace_path):
        """Parse .ptrace file to get power values per block per timestep."""
        with open(ptrace_path, 'r') as f:
            lines = f.readlines()

        header = lines[0].strip().split('\t')
        self.ptrace_names = header

        power_data = []
        for line in lines[1:]:
            values = [float(v) for v in line.strip().split('\t')]
            power_data.append(values)

        self.power_trace = np.array(power_data)  # shape: (n_timesteps, n_blocks)
        return self.power_trace

    def get_chip_dimensions(self):
        """Compute total chip dimensions from floorplan."""
        if not self.blocks:
            raise ValueError("Floorplan not loaded")

        max_x = max(b['left_x'] + b['width'] for b in self.blocks)
        max_y = max(b['bottom_y'] + b['height'] for b in self.blocks)
        min_x = min(b['left_x'] for b in self.blocks)
        min_y = min(b['bottom_y'] for b in self.blocks)

        Lx = max_x - min_x
        Ly = max_y - min_y
        return Lx, Ly, min_x, min_y

    def get_thermal_properties(self):
        """Extract thermal properties from config and materials."""
        mat_name = self.config.get('material_chip', 'silicon')
        if mat_name in self.materials:
            k = self.materials[mat_name]['k']
            rho_cp = self.materials[mat_name]['rho_cp']
        else:
            k = self.config.get('k_chip', 130.0)
            rho_cp = self.config.get('p_chip', 1630300.0)

        alpha = k / rho_cp
        t_chip = self.config.get('t_chip', 0.00015)
        ambient = self.config.get('ambient', 318.15)
        dt = self.config.get('sampling_intvl', 0.01)
        r_convec = self.config.get('r_convec', 0.1)
        grid_rows = int(self.config.get('grid_rows', 64))
        grid_cols = int(self.config.get('grid_cols', 64))

        return {
            'k': k,
            'rho_cp': rho_cp,
            'alpha': alpha,
            't_chip': t_chip,
            'T_ambient': ambient,
            'dt': dt,
            'r_convec': r_convec,
            'grid_rows': grid_rows,
            'grid_cols': grid_cols,
        }

    def power_to_grid(self, power_values, Nx, Ny):
        """
        Map block-level power (W) to grid-level volumetric power density (W/m³).

        For each grid cell, sum power contributions from overlapping blocks,
        divide by cell volume to get volumetric heat generation rate.
        """
        Lx, Ly, x_offset, y_offset = self.get_chip_dimensions()
        props = self.get_thermal_properties()
        t_chip = props['t_chip']

        dx = Lx / Nx
        dy = Ly / Ny

        Q = np.zeros((Nx, Ny))

        for idx, block in enumerate(self.blocks):
            block_name = block['name']
            if block_name in self.ptrace_names:
                power_idx = self.ptrace_names.index(block_name)
                power_W = power_values[power_idx]
            else:
                continue

            bx0 = block['left_x'] - x_offset
            by0 = block['bottom_y'] - y_offset
            bx1 = bx0 + block['width']
            by1 = by0 + block['height']

            # Power density within the block: P / (width * height * thickness)
            block_volume = block['width'] * block['height'] * t_chip
            q_block = power_W / block_volume  # W/m³

            # Find grid cells that overlap with this block
            ix_start = max(0, int(np.floor(bx0 / dx)))
            ix_end = min(Nx, int(np.ceil(bx1 / dx)))
            iy_start = max(0, int(np.floor(by0 / dy)))
            iy_end = min(Ny, int(np.ceil(by1 / dy)))

            for ix in range(ix_start, ix_end):
                for iy in range(iy_start, iy_end):
                    # Compute overlap fraction
                    cell_x0 = ix * dx
                    cell_x1 = (ix + 1) * dx
                    cell_y0 = iy * dy
                    cell_y1 = (iy + 1) * dy

                    overlap_x = max(0, min(cell_x1, bx1) - max(cell_x0, bx0))
                    overlap_y = max(0, min(cell_y1, by1) - max(cell_y0, by0))
                    overlap_area = overlap_x * overlap_y
                    cell_area = dx * dy

                    Q[ix, iy] += q_block * (overlap_area / cell_area)

        return Q

    def get_dnf_inputs(self, timestep=0, Nx=None, Ny=None):
        """
        Get all inputs needed for DNF solver at a given timestep.

        Returns dict with: Q (power map), alpha, dt, T_ambient, Lx, Ly, Nx, Ny, k, rho_cp
        """
        props = self.get_thermal_properties()
        Lx, Ly, _, _ = self.get_chip_dimensions()

        if Nx is None:
            Nx = props['grid_rows']
        if Ny is None:
            Ny = props['grid_cols']

        if hasattr(self, 'power_trace'):
            power_values = self.power_trace[timestep]
        else:
            raise ValueError("Power trace not loaded")

        Q = self.power_to_grid(power_values, Nx, Ny)

        return {
            'Q': Q,
            'alpha': props['alpha'],
            'k': props['k'],
            'rho_cp': props['rho_cp'],
            'dt': props['dt'],
            'T_ambient': props['T_ambient'],
            'Lx': Lx,
            'Ly': Ly,
            'Nx': Nx,
            'Ny': Ny,
            't_chip': props['t_chip'],
            'r_convec': props['r_convec'],
        }

    def get_average_power_map(self, Nx=None, Ny=None):
        """Get time-averaged power map (for steady-state comparison)."""
        props = self.get_thermal_properties()
        if Nx is None:
            Nx = props['grid_rows']
        if Ny is None:
            Ny = props['grid_cols']

        avg_power = np.mean(self.power_trace, axis=0)
        Q_avg = self.power_to_grid(avg_power, Nx, Ny)
        return Q_avg
