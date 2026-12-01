set_directive_interface -mode ap_fifo "gemm" D_out

#dim = 11, for iob
array_partition,16,[1 2 4 8],[cyclic]




#dim = 10, for loop1
loop_opt,3,2
0,lp2,pipeline,unroll,[1 2 4 8]
1,lp3,pipeline,unroll,[1 2 4 8]
2,lp3,,unroll,[1 2 4 8]


#should be dim = 10, for loop2
loop_opt,3,2
0,lp4,pipeline,unroll,[1 2 4 8]
1,lp5,pipeline,unroll,[1 2 4 8]
2,lp5,,unroll,[1 2 4 8]
