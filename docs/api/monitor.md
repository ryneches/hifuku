# Checkpoint Monitors

A monitor is a plain callable that names the values it wants as its parameters.
The driver reads the signature once, at setup, and then calls the monitor by
keyword with exactly those values.

```python
def watch(iters, n_filled, best_logL):    # free
    bar.update(iters)

def watch(iters, elite_ij, elite_logL, grid):   # free: read for the landscape
    chart.show(elite_ij, elite_logL)

def watch(iters, logL_map):               # one bounded transfer
    queue.put((iters, logL_map))

def watch(iters, trees):                  # state read and rebuild
    popup.update(iters, trees)
```

A value that costs a device read is read only when a monitor names it. An
unknown name raises before any survey work starts. Every snapshot is a copy and
can be pickled, so a monitor that sends checkpoints to another process is one
line.

The default reporter shows the growth exponent `beta` under the QD-score rule,
and the coverage and precision rates under the rate rule.

::: hifuku.monitor.bind_monitor

::: hifuku.monitor.Checkpoint

::: hifuku.monitor.BoundMonitor

::: hifuku.monitor.default_reporter
