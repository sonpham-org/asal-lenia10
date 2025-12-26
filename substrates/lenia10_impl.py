# Lenia10: 10-channel discrete Lenia for ARC
# Based on the original Lenia implementation from https://github.com/maxencefaldor/Leniabreeder/tree/main/lenia

from typing import Any
from functools import partial
from dataclasses import dataclass
from collections import namedtuple

import jax
import jax.numpy as jnp


Carry10 = namedtuple('Carry10', ['world', 'param', 'asset', 'temp'])
Accum10 = namedtuple('Accum10', ['phenotype', 'stats'])
Param10 = namedtuple('Params10', ['m', 's', 'h'])
Asset10 = namedtuple('Asset10', ['fK', 'X', 'R', 'T'])
Temp10 = namedtuple('Temp10', ['last_center', 'last_shift', 'total_shift', 'last_angle'])
Stats10 = namedtuple('Stats10', ['mass', 'center_x', 'center_y', 'linear_velocity', 'angle', 'angular_velocity', 'is_empty', 'is_full', 'is_spread'])


bell = lambda x, mean, stdev: jnp.exp(-((x-mean)/stdev)**2 / 2)
growth = lambda x, mean, stdev: 2 * bell(x, mean, stdev) - 1


@dataclass
class ConfigLenia10:
    """Configuration for 10-channel Lenia (for ARC)"""
    # World
    world_size: int = 128
    n_channels: int = 10  # 10 colors for ARC
    
    # Simulation
    n_step: int = 200
    
    # Genotype
    init_cells_size: int = 32
    
    # Temperature for discretization (lower = sharper)
    temperature: float = 0.1


class Lenia10:
    """
    10-channel discrete Lenia for ARC.
    Each channel represents one of the 10 ARC colors (0-9).
    Channels interact through convolution kernels.
    """
    
    def __init__(self, config: ConfigLenia10):
        self._config = config
        self.n_channels = config.n_channels
        
        # Each channel has its own kernel (10 total)
        # Genotype: 3 params per channel (m, s, h) + initial cells
        self.n_params = 3 * self.n_channels
        self.n_cells = config.init_cells_size * config.init_cells_size * self.n_channels
        self.n_gene = self.n_params + self.n_cells
        
    def create_world_from_cells(self, cells):
        """Place cells in the center of a world grid"""
        mid = self._config.world_size // 2
        cy, cx = cells.shape[0], cells.shape[1]
        
        # Create empty world (all background color 0)
        A = jnp.zeros((self._config.world_size, self._config.world_size, self.n_channels))
        A = A.at[:, :, 0].set(1.0)  # Initialize to background color
        
        # Place cells in center
        A = A.at[mid-cx//2:mid+cx-cx//2, mid-cy//2:mid+cy-cy//2, :].set(cells)
        return A
    
    def default_genotype(self, rng):
        """Create a default genotype with small random initialization"""
        # Default parameters for each channel
        m_default = jnp.ones(self.n_channels) * 0.15  # Mean
        s_default = jnp.ones(self.n_channels) * 0.065  # Std dev
        h_default = jnp.ones(self.n_channels) * 0.15   # Height
        
        init_params = jnp.concatenate([m_default, s_default, h_default])
        
        # Random initial cells (one-hot encoded)
        key1, key2 = jax.random.split(rng)
        random_colors = jax.random.randint(
            key1, 
            (self._config.init_cells_size, self._config.init_cells_size),
            0, self.n_channels
        )
        init_cells = jax.nn.one_hot(random_colors, self.n_channels)
        
        genotype = jnp.concatenate([init_params, init_cells.flatten()])
        return genotype
    
    def load_genotype(self, genotype=None, rng=None):
        """Load a genotype and create initial carry state"""
        if genotype is None:
            genotype = self.default_genotype(rng)
        
        # Extract parameters
        params = genotype[:self.n_params]
        m = params[:self.n_channels]
        s = params[self.n_channels:2*self.n_channels]
        h = params[2*self.n_channels:3*self.n_channels]
        
        # Extract and reshape cells
        cells = genotype[self.n_params:].reshape(
            (self._config.init_cells_size, self._config.init_cells_size, self.n_channels)
        )
        
        # Create world from cells
        A = self.create_world_from_cells(cells)
        
        # Calculate kernels (one per channel)
        R = 12  # Kernel radius
        T = 2   # Time scale
        mid = self._config.world_size // 2
        X = jnp.mgrid[-mid:mid, -mid:mid] / R  # (2, y, x)
        D = jnp.linalg.norm(X, axis=0)  # (y, x)
        
        # Create 10 separate kernels (one per color channel)
        # Simple Gaussian kernels for now
        Ks = []
        for i in range(self.n_channels):
            # Each channel has slightly different kernel properties
            r = 0.5 + i * 0.05  # Radius variation
            K = (D < 1.0) * bell(D, 0.5, 0.15 + i * 0.01)
            Ks.append(K)
        
        K = jnp.stack(Ks, axis=-1)  # (y, x, 10)
        nK = K / jnp.sum(K, axis=(0, 1), keepdims=True)  # Normalize
        fK = jnp.fft.fft2(jnp.fft.fftshift(nK, axes=(0, 1)), axes=(0, 1))
        
        # Pack initial carry
        init_carry = Carry10(
            world=A,
            param=Param10(m, s, h),
            asset=Asset10(fK, X, R, T),
            temp=Temp10(jnp.zeros(2), jnp.zeros(2, dtype=int), jnp.zeros(2, dtype=int), 0.0)
        )
        
        return init_carry, genotype
    
    def express_genotype(self, carry, genotype):
        """Update carry state from genotype"""
        params = genotype[:self.n_params]
        m = params[:self.n_channels]
        s = params[self.n_channels:2*self.n_channels]
        h = params[2*self.n_channels:3*self.n_channels]
        
        cells = genotype[self.n_params:].reshape(
            (self._config.init_cells_size, self._config.init_cells_size, self.n_channels)
        )
        
        A = self.create_world_from_cells(cells)
        
        carry = carry._replace(world=A)
        carry = carry._replace(param=Param10(m, s, h))
        return carry
    
    @partial(jax.jit, static_argnames=("self", "phenotype_size", "center_phenotype", "record_phenotype",))
    def step(self, carry: Carry10, unused: Any, phenotype_size, center_phenotype, record_phenotype):
        """Execute one Lenia10 update step"""
        # Unpack data
        A = carry.world  # (y, x, 10) - soft probabilities
        m, s, h = carry.param
        fK, X, R, T = carry.asset
        last_center, last_shift, total_shift, last_angle = carry.temp
        
        m = m[None, None, ...]  # (1, 1, 10)
        s = s[None, None, ...]  # (1, 1, 10)
        h = h[None, None, ...]  # (1, 1, 10)
        
        # Center world
        A = jnp.roll(A, -last_shift, axis=(-3, -2))
        
        # Multi-channel Lenia step
        # Each channel evolves based on convolution with its kernel
        fA = jnp.fft.fft2(A, axes=(-3, -2))  # (y, x, 10)
        U = jnp.real(jnp.fft.ifft2(fK * fA, axes=(-3, -2)))  # (y, x, 10)
        
        # Apply growth function per channel
        G = growth(U, m, s) * h  # (y, x, 10)
        
        # Update: continuous dynamics
        next_A_continuous = jnp.clip(A + 1/T * G, 0, 1)  # (y, x, 10)
        
        # Normalize to valid probability distribution
        next_A_continuous = next_A_continuous / (jnp.sum(next_A_continuous, axis=-1, keepdims=True) + 1e-8)
        
        # Discretization: soft (for gradients) + hard (for forward pass)
        temperature = self._config.temperature
        soft_probs = jax.nn.softmax(next_A_continuous / temperature, axis=-1)
        
        # Straight-through estimator: hard in forward, soft in backward
        hard_indices = jnp.argmax(soft_probs, axis=-1)
        hard_one_hot = jax.nn.one_hot(hard_indices, self.n_channels)
        next_A = hard_one_hot + soft_probs - jax.lax.stop_gradient(soft_probs)
        
        # Calculate center of mass
        m00 = A.sum()
        AX = next_A.sum(axis=-1)[None, ...] * X  # (2, y, x)
        center = AX.sum(axis=(-2, -1)) / (m00 + 1e-8)  # (2,)
        shift = (center * R).astype(int)
        total_shift += shift
        
        # Get phenotype
        mid = self._config.world_size // 2
        half_size = phenotype_size // 2
        
        if record_phenotype:
            if center_phenotype:
                phenotype = next_A
            else:
                phenotype = jnp.roll(next_A, total_shift - shift, axis=(0, 1))
            phenotype = phenotype[mid-half_size:mid+half_size, mid-half_size:mid+half_size]
        else:
            phenotype = None
        
        # Calculate statistics
        mass = m00 / R / R
        actual_center = center + total_shift / R
        center_diff = center - last_center + last_shift / R
        linear_velocity = jnp.linalg.norm(center_diff) * T
        
        angle = jnp.arctan2(center_diff[1], center_diff[0]) / jnp.pi
        angle_diff = (angle - last_angle + 3) % 2 - 1
        angle_diff = jax.lax.cond(linear_velocity > 0.01, lambda: angle_diff, lambda: 0.0)
        angular_velocity = angle_diff * T
        
        is_empty = (next_A < 0.1).all(axis=(-3, -2)).any()
        borders = next_A[..., 0, :, :].sum() + next_A[..., -1, :, :].sum() + \
                  next_A[..., :, 0, :].sum() + next_A[..., :, -1, :].sum()
        is_full = borders > 0.1
        is_spread = A[mid-half_size:mid+half_size, mid-half_size:mid+half_size].sum()/m00 < 0.9
        
        # Pack output
        carry = carry._replace(world=next_A)
        carry = carry._replace(temp=Temp10(center, shift, total_shift, angle))
        stats = Stats10(mass, actual_center[1], -actual_center[0], linear_velocity, 
                       angle, angular_velocity, is_empty, is_full, is_spread)
        accum = Accum10(phenotype, stats)
        
        return carry, accum
