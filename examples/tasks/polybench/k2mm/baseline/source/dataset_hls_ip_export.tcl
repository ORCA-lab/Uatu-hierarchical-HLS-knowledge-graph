open_project hls_prj
open_solution solution
set_top k2mm
add_files src/k2mm.c
add_files src/k2mm.h
set_part xczu9eg-ffvb1156-2-i
create_clock -period 10 -name default
#source opt.tcl

config_export -vivado_impl_strategy Flow_Quick -vivado_synth_strategy Flow_RuntimeOptimized
