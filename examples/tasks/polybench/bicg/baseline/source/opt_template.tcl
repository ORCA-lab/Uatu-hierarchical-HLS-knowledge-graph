set_directive_interface -mode ap_fifo "bicg" s_out
set_directive_interface -mode ap_fifo "bicg" q_out

#dim = 4, for iob
array_partition,8,[1 2 4 8],[cyclic]


#dim = 10, for loop1
loop_opt,3,2
0,lp1,pipeline,unroll,[1 2 4 8]
1,lp2,pipeline,unroll,[1 2 4 8]
2,lp2,,unroll,[1 2 4 8]


#should be dim = 10, for loop2
loop_opt,3,2
0,lp3,pipeline,unroll,[1 2 4 8]
1,lp4,pipeline,unroll,[1 2 4 8]
2,lp4,,unroll,[1 2 4 8]
