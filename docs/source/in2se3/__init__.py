"""
In₂Se₃ atomic column finding: Atomap vs Atomap + mpfit vs U-Net.

One module per part of the pipeline. Import only the parts you need, e.g.

    from in2se3.mpfit import mpfit                  # the mpfit fit alone
    from in2se3.atomap_finder import run_atomap     # Atomap on one image
    from in2se3.geometry import find_pairs          # distances from any coordinates

Importing the package itself imports nothing heavy; PyTorch and AtomAI are
loaded only by in2se3.unet.
"""
