open_project hls_prj
open_solution solution
set_top atax
add_files src/atax.c
add_files src/atax.h
set_part xczu9eg-ffvb1156-2-i
create_clock -period 10 -name default

config_export -vivado_impl_strategy Flow_Quick -vivado_synth_strategy Flow_RuntimeOptimized
