import jax
import evosax

from .boids import Boids
from .lenia import Lenia
from .lenia10 import Lenia10
from .plife import ParticleLife
from .plife_plus import ParticleLifePlus
from .plenia import ParticleLenia
from .dnca import DNCA
from .nca import NCA
from .gol import GameOfLife


def create_substrate(substrate_name, params=None):
    """
    Create the substrate given a substrate name.
    The substrate parameterizes the space of simulations to search over.
    It has the following methods attached to it:
        - substrate.default_params(rng) to sample random parameters
        - substrate.init_state(rng, params) to sample the state from the initial state distribution
        - substrate.step_state(rng, state, params) to step the state forward one timestep
    
    Args:
        substrate_name: Name of the substrate to create
        params: Optional dict of parameters to override defaults. If None, uses default parameters.
    
    Possible substrate names:
        - 'boids': Boids
        - 'lenia': Lenia
        - 'lenia10': Lenia10 (10-channel discrete for ARC)
        - 'plife': ParticleLife
        - 'plife_plus': ParticleLifePlus
        - 'plenia': ParticleLenia
        - 'dnca': DNCA
        - 'nca_d1': NCA with d_state=1
        - 'nca_d3': NCA with d_state=3
        - 'gol': GameOfLife
    """
    if params is None:
        params = {}
    
    rollout_steps = 1000
    if substrate_name=='boids':
        default_params = dict(n_boids=128, n_nbrs=16, visual_range=0.1, speed=0.5, 
                            controller='network', dt=0.01, bird_render_size=0.015, 
                            bird_render_sharpness=40.)
        default_params.update(params)
        substrate = Boids(**default_params)
    elif substrate_name=='lenia':
        default_params = dict(grid_size=128, center_phenotype=True, phenotype_size=64, 
                            start_pattern="5N7KKM", clip1=1.)
        default_params.update(params)
        substrate = Lenia(**default_params)
        rollout_steps = 256
    elif substrate_name=='lenia10':
        default_params = dict(grid_size=128, center_phenotype=True, phenotype_size=30, 
                            clip1=1., temperature=0.1)
        default_params.update(params)
        substrate = Lenia10(**default_params)
        rollout_steps = 256
    elif substrate_name=='plife':
        default_params = dict(n_particles=5000, n_colors=6, search_space="beta+alpha", 
                            dt=2e-3, render_radius=1e-2)
        default_params.update(params)
        substrate = ParticleLife(**default_params)
    elif substrate_name=='plife_plus':
        default_params = dict(n_particles=1000, dt=0.02, render_radius=0.04, 
                            sharpness=30., background_color='black')
        default_params.update(params)
        substrate = ParticleLifePlus(**default_params)
    elif substrate_name=='plenia':
        default_params = dict(n_particles=200, dt=0.1)
        default_params.update(params)
        substrate = ParticleLenia(**default_params)
    elif substrate_name=='dnca':
        default_params = dict(grid_size=128, d_state=8, n_groups=1, identity_bias=0., 
                            temperature=1e-3)
        default_params.update(params)
        substrate = DNCA(**default_params)
    elif substrate_name=='nca_d1':
        default_params = dict(grid_size=128, d_state=1, p_drop=0.5, dt=0.1)
        default_params.update(params)
        substrate = NCA(**default_params)
    elif substrate_name=='nca_d3':
        default_params = dict(grid_size=128, d_state=3, p_drop=0.5, dt=0.1)
        default_params.update(params)
        substrate = NCA(**default_params)
    elif substrate_name=='gol':
        default_params = dict(grid_size=64)
        default_params.update(params)
        substrate = GameOfLife(**default_params)
        rollout_steps = 1024
    else:
        raise ValueError(f"Unknown substrate name: {substrate_name}")
    substrate.name = substrate_name
    substrate.rollout_steps = rollout_steps
    return substrate

class FlattenSubstrateParameters():
    def __init__(self, substrate):
        self.substrate = substrate
        self.param_reshaper = evosax.ParameterReshaper(self.substrate.default_params(jax.random.PRNGKey(0)))
        self.n_params = self.param_reshaper.total_params

    def default_params(self, rng):
        params = self.substrate.default_params(rng)
        return self.param_reshaper.flatten_single(params)
    
    def init_state(self, rng, params):
        params = self.param_reshaper.reshape_single(params)
        return self.substrate.init_state(rng, params)
    
    def step_state(self, rng, state, params):
        params = self.param_reshaper.reshape_single(params)
        return self.substrate.step_state(rng, state, params)
    
    def render_state(self, state, params, img_size=None):
        params = self.param_reshaper.reshape_single(params)
        return self.substrate.render_state(state, params, img_size)
    
    def __getattr__(self, name):
        return getattr(self.substrate, name)