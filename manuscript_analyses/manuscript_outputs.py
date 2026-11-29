"""
Where the paper's results are written, and how its figures are saved.

All tables and figures are generated under OUTPUT_ROOT, one sub-folder per analysis. Scripts never overwrite a
finished analysis under OUTPUT_ROOT (each checks before writing); the pretrained models and embeddings are written
elsewhere.

Figures are saved twice: PNG (300 dpi) for viewing, and TIFF for submission following PLOS Computational Biology's
figure requirements (RGB without alpha channel, LZW compression, 300 dpi).
"""
import hashlib
from pathlib import Path

from PIL import Image

from LabData import config_global

BASE_DIR = Path(config_global.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
OUTPUT_ROOT = BASE_DIR.joinpath('Revised_manuscript_outputs')
JOBS_DIR = BASE_DIR.joinpath('jobs')   # working folder of the cluster queue jobs (their logs)

# one folder per analysis
TABLES_1_2_DIR = OUTPUT_ROOT.joinpath('Tables_1_2')                  # Tables 1-2, S1-S2 Tables
CROSS_COHORT_DIR = OUTPUT_ROOT.joinpath('Cross_cohort')              # cross-cohort figure and its absolute-score heatmaps
LEAVE_HPP_OUT_DIR = OUTPUT_ROOT.joinpath('Leave_HPP_out')            # pretraining without 10_IL: tables and figure
BASELINES_DIR = OUTPUT_ROOT.joinpath('Baselines')                    # PCA, vanilla AE, CLR, MGM: tables and figures
SUPPLEMENTARY_TABLES_DIR = OUTPUT_ROOT.joinpath('Supplementary_tables')  # datasets / metadata table

DPI = 300


def input_checksums(paths):
    """sha256 of each input file, written to an analysis' config.txt so that its inputs can be verified later."""
    checksums = {}
    for path in paths:
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                digest.update(chunk)
        checksums[str(path)] = digest.hexdigest()
    return checksums


def save_figure(fig, path_without_suffix: Path):
    """Save a matplotlib figure as <path>.png and <path>.tif (RGB, LZW, 300 dpi). Refuses to overwrite."""
    png, tif = path_without_suffix.with_suffix('.png'), path_without_suffix.with_suffix('.tif')
    for path in (png, tif):
        if path.exists():
            raise FileExistsError(f'{path} already exists, not overwriting')
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=DPI, bbox_inches='tight', facecolor='white')
    with Image.open(png) as image:
        image.convert('RGB').save(tif, format='TIFF', compression='tiff_lzw', dpi=(DPI, DPI))
    return png, tif
