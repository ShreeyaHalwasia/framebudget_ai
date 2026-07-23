# Measured profiles

`squeezenet_cpu_measured.json` contains the local ONNX Runtime CPU benchmark. It records inference timings, tensor signatures, runtime and provider information, and the model checksum.

The timed region covers synchronous inference only. It excludes image preprocessing, output processing, and renderer work. The reported deadline-miss rate is therefore specific to inference calls.
