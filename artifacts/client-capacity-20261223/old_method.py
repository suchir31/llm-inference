"""Old scale_cuda CPU method: RUSAGE_CHILDREN delta around the whole run.py subprocess / wall time."""
import resource, subprocess, sys, time
ru0 = resource.getrusage(resource.RUSAGE_CHILDREN); t0 = time.time()
subprocess.run([sys.executable, 'bench/run.py'] + sys.argv[1:], check=True, stdout=subprocess.DEVNULL)
el = time.time() - t0; ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
print(f'old method: cpu {cpu:.2f} s over {el:.2f} s wall = {100*cpu/el:.1f}% of a core')
