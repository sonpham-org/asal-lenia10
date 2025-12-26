import jax
import jax.numpy as jnp

from .lenia10_impl import ConfigLenia10
from .lenia10_impl import Lenia10 as Lenia10Impl


def inv_sigmoid(x):
    return jnp.log(x) - jnp.log1p(-x)


# ARC color palette (0-9)
ARC_COLORMAP = jnp.array([
    [0, 0, 0],           # 0: black
    [0, 116, 217],       # 1: blue
    [255, 65, 54],       # 2: red
    [46, 204, 64],       # 3: green
    [255, 220, 0],       # 4: yellow
    [170, 170, 170],     # 5: grey
    [240, 18, 190],      # 6: magenta
    [255, 133, 27],      # 7: orange
    [127, 219, 255],     # 8: azure/light blue
    [135, 12, 37],       # 9: maroon
], dtype=jnp.float32)


"""
The Lenia10 substrate for ARC.
10-channel discrete cellular automaton where each channel represents one of the 10 ARC colors.
"""
class Lenia10():
    def __init__(self, grid_size=128, center_phenotype=True, phenotype_size=30, 
                 clip1=jnp.inf, clip2=jnp.inf, temperature=0.1):
        """
        Args:
            grid_size: Size of the simulation grid
            center_phenotype: Whether to center the phenotype observation
            phenotype_size: Size of the observed phenotype (output grid)
            clip1: Clipping for dynamic parameters
            clip2: Clipping for initial state parameters
            temperature: Temperature for soft-to-hard discretization (lower = sharper)
        """
        self.grid_size = grid_size
        self.center_phenotype = center_phenotype
        self.phenotype_size = phenotype_size
        self.config_lenia = ConfigLenia10(
            world_size=grid_size,
            init_cells_size=phenotype_size,
            temperature=temperature
        )
        self.lenia = Lenia10Impl(self.config_lenia)
        
        self.clip1, self.clip2 = clip1, clip2
        
        # Create a default genotype
        rng = jax.random.PRNGKey(0)
        init_carry, init_genotype = self.lenia.load_genotype(rng=rng)
        self.init_carry = init_carry
        self.init_genotype = init_genotype
        self.base_params = inv_sigmoid(self.init_genotype.clip(1e-6, 1.-1e-6))
    
    def default_params(self, rng):
        """Generate default parameter perturbations (small noise)"""
        return jax.random.normal(rng, self.base_params.shape) * 0.1
    
    def init_state(self, rng, params):
        """Initialize the Lenia10 state with parameters"""
        # Split params into dynamic (channel parameters) and initial (initial cells)
        n_dynamic = 3 * 10  # 3 params × 10 channels
        base_dyn, base_init = self.base_params[:n_dynamic], self.base_params[n_dynamic:]
        params_dyn, params_init = params[:n_dynamic], params[n_dynamic:]
        
        # Apply perturbations with clipping
        params_dyn = jax.nn.sigmoid(base_dyn + jnp.clip(params_dyn, -self.clip1, self.clip1))
        params_init = jax.nn.sigmoid(base_init + jnp.clip(params_init, -self.clip2, self.clip2))
        params = jnp.concatenate([params_dyn, params_init], axis=0)
        
        # Express genotype to create initial world state
        carry = self.lenia.express_genotype(self.init_carry, params)
        
        # Initial state: one-hot grid (phenotype_size × phenotype_size × 10)
        initial_grid = jax.nn.one_hot(
            jnp.zeros((self.phenotype_size, self.phenotype_size), dtype=jnp.int32), 
            10
        )
        state = dict(carry=carry, img=initial_grid)
        
        # Run one step to get non-zero initial image
        return self.step_state(rng, state, params)
    
    def step_state(self, rng, state, params):
        """Execute one timestep of Lenia10"""
        carry, accum = self.lenia.step(
            state['carry'], 
            None, 
            phenotype_size=self.phenotype_size, 
            center_phenotype=self.center_phenotype, 
            record_phenotype=True
        )
        
        # accum.phenotype is (phenotype_size, phenotype_size, 10) - one-hot encoded
        return dict(carry=carry, img=accum.phenotype)
    
    def render_state(self, state, params, img_size=None):
        """
        Render the state as an RGB image for CLIP.
        
        Returns:
            img: (H, W, 3) array with RGB values in [0, 1]
        """
        # Convert one-hot (H, W, 10) to discrete colors (H, W)
        discrete_colors = jnp.argmax(state['img'], axis=-1)
        
        # Map discrete colors to RGB using ARC colormap
        rgb_img = ARC_COLORMAP[discrete_colors] / 255.0  # (H, W, 3) in [0, 1]
        
        if img_size is not None:
            # Resize using nearest neighbor to preserve sharp color boundaries
            rgb_img = jax.image.resize(rgb_img, (img_size, img_size, 3), method='nearest')
        
        return rgb_img
    
    def get_color_grid(self, state):
        """
        Get the discrete color grid directly.
        
        Returns:
            (H, W) array with integer values 0-9
        """
        return jnp.argmax(state['img'], axis=-1)
