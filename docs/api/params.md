# Run Parameters

Every value that controls a survey is a field of one of these two classes, one
key of the plan file, and one command-line flag. The command-line surface is
generated from `dataclasses.fields()`, so a new field reaches all three places.

`ArchiveParams` holds the values with the same meaning on every backend.
`GpuParams` holds the values only a device backend can use. The two stay
separate so that a device value on a host run is an error and not a setting with
no effect.

A caller gives ordered override layers to `resolve`: the backend capability
defaults, then the plan file, then the command-line flags. A later layer wins.

::: hifuku.params.ArchiveParams

::: hifuku.params.GpuParams
