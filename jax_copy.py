import sys
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

assert jax.default_backend() == "gpu", jax.default_backend()
x = jnp.arange(16.0)
c = np.arange(16.0, dtype=np.float32)
programs = {
    "identity": (lambda: jax.jit(lambda a: a)(x), c),
    "twice": (lambda: jax.jit(lambda a: (a, a))(x)[1], c),
    "const_out": (lambda: jax.jit(lambda: jnp.arange(16.0))(), c),
    "const_pair": (lambda: jax.jit(lambda: (jnp.ones(16), jnp.ones(16)))()[1], np.ones(16)),
    "scan": (lambda: lax.scan(lambda s, a: (s + a, s), 0.0, x)[0], c.sum()),
    "cond": (lambda: jax.jit(lambda p, a: lax.cond(p, lambda v: v, lambda v: -v, a))(True, x), c),
    "while": (lambda: jax.jit(lambda a: lax.while_loop(lambda s: s[0] < 3, lambda s: (s[0] + 1, s[1]), (0, a))[1])(x), c),
}
fn, want = programs[sys.argv[1]]
assert np.allclose(np.asarray(fn()), want)
print("OK", sys.argv[1])
