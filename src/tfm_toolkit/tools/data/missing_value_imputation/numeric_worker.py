"""Bind a benchmark subprocess before importing numerical libraries."""
import argparse
import os
import runpy
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-cores',required=True)
    parser.add_argument('--track',choices=['numeric','mixed'],default='numeric')
    parser.add_argument('benchmark_args',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    try:
        cores=[int(value) for value in args.cpu_cores.split(',')]
    except ValueError:
        parser.error('CPU cores must be comma-separated integers')
    if not 1<=len(cores)<=4 or len(set(cores))!=len(cores):
        parser.error('Each worker requires one to four distinct CPU cores')
    if not hasattr(os,'sched_getaffinity') or not set(cores)<=os.sched_getaffinity(0):
        parser.error('Requested CPU cores must belong to this Linux allocation')
    os.sched_setaffinity(0,set(cores))
    if not args.benchmark_args or args.benchmark_args[0]!='--':
        parser.error('Separate benchmark arguments with --')
    sys.argv=[args.track+'_benchmark',*args.benchmark_args[1:]]
    runpy.run_module('tfm_toolkit.tools.data.missing_value_imputation.'+args.track+'_benchmark',run_name='__main__')


if __name__=='__main__':
    main()
