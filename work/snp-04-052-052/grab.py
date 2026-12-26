"""Copy the instance and the best known solution next to the results for quick structure checks."""
import sys, os, shutil
os.makedirs('out', exist_ok=True); shutil.copy(sys.argv[1], 'out/'); shutil.copy(sys.argv[1].replace('.mps.gz', '.sol.gz'), 'out/')
