from birdnet_detect_and_cluster import BirdNetParser
from clean_segments import CleanSegments
from configs import config
from pathlib import Path
from ml_parameters.ml_parameters import UMAPParams, HDBSCANClusters
from connection import SQLServerConnection
import datetime, logging


LOG_FILE_PATH = config.LOG_FILE_PATH
LOG_MESSAGE = '%(asctime)s -%(process)d - %(levelname)s - %(message)s'
LOG_TIME = '%d-%b-%y %H:%M:%S'
EXTERNAL_DRIVE = config.EXTERNAL_DRIVE
AUDIO_PATH = config.ROOT_PATH / Path("audio_batches")
CLIPS_PATH = config.ROOT_PATH / Path("segment_clips")
DETECTION_LINKS = config.ROOT_PATH / Path("links_detections")
CLUSTER_LINKS = config.ROOT_PATH / Path("links_clusters")
CSV_PATH = config.ROOT_PATH / Path("worksheet_to_database")
TRIAGE_CLIPS = config.ROOT_PATH / Path("triage_clips")
SPECIES_LIST = (config.DRIVE_ROOT /  Path("Users/Andrew Wolfe/PycharmProjectsP/chip_bot_parser/species")
                / config.SPECIES_LIST)
SPECIES_LIST_TRIAGE = (config.DRIVE_ROOT /  Path("Users/Andrew Wolfe/PycharmProjectsP/chip_bot_parser/species")
                / config.SPECIES_LIST_TRIAGE)
MIN_CONFIDENCE = config.MIN_CONFIDENCE
OVERLAP = config.OVERLAP
MIN_CLUSTER_SIZE = config.MIN_CLUSTER_SIZE
MIN_SAMPLES = config.MIN_SAMPLES
CLUSTER_METRIC = config.CLUSTER_METRIC
CLUSTER_SELECTION_EPSILON = config.CLUSTER_SELECTION_EPSILON
N_NEIGHBORS = config.N_NEIGHBORS
MIN_DISTANCE = config.MIN_DISTANCE
N_COMPONENTS = config.N_COMPONENTS
NMAP_METRIC = config.NMAP_METRIC
RANDOM_STATE = config.RANDOM_STATE
N_NEIGHBORS_VIZ = config.N_NEIGHBORS_VIZ
MIN_DISTANCE_VIZ = config.MIN_DISTANCE_VIZ
N_COMPONENTS_VIZ = config.N_COMPONENTS_VIZ
NMAP_METRIC_VIZ = config.NMAP_METRIC_VIZ
RANDOM_STATE_VIZ = config.RANDOM_STATE_VIZ
ANALYSIS_RUN_TEXT = config.ANALYSIS_RUN_TEXT
ANALYZE_FILE_GROUP = config.ANALYZE_FILE_GROUP
SQLSERVER_NAME = config.SQLSERVER_NAME
SQLSERVER_DATABASE = config.SQLSERVER_DATABASE
SQLSERVER_USERNAME = config.SQLSERVER_USERNAME
SQLSERVER_TOKEN = config.SQLSERVER_TOKEN
SQLSERVER_KEY = config.SQLSERVER_KEY
PINECONE_KEY = config.PINECONE_KEY
BIRDNET_MODEL_VERSION = config.BIRDNET_MODEL_VERSION
GAP_TOLERANCE_MS = config.GAP_TOLERANCE_MS
MIN_CLUSTER_PROBABILITY = config.MIN_CLUSTER_PROBABILITY
SPECIES_IGNORE_2022_TAXONOMY = config.SPECIES_IGNORE_2022_TAXONOMY
MIN_CONFIDENCE_TRIAGE = config.MIN_CONFIDENCE_TRIAGE


def initialize_logger():
    full_path = LOG_FILE_PATH + '/' + datetime.datetime.now().strftime("%Y-%m-%d") + '.log'
    global_format = logging.Formatter(LOG_MESSAGE, LOG_TIME)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    file_logger = logging.FileHandler(full_path)
    file_logger.setLevel(logging.INFO)
    file_logger.setFormatter(global_format)
    logger.addHandler(file_logger)
    return logger

def initialize_umap():
    umap_params = UMAPParams(n_neighbors=N_NEIGHBORS, min_distance=MIN_DISTANCE, random_state=RANDOM_STATE,
                             n_components=N_COMPONENTS, metric=NMAP_METRIC)
    return umap_params


def initialize_umap_viz():
    umap_params_viz = UMAPParams(n_neighbors=N_NEIGHBORS_VIZ, min_distance=MIN_DISTANCE_VIZ,
                                 random_state=RANDOM_STATE_VIZ, n_components=N_COMPONENTS_VIZ, metric=NMAP_METRIC_VIZ)
    return umap_params_viz


def initialize_hdbscan():
    hdbscan_params = HDBSCANClusters(min_samples=MIN_SAMPLES, min_cluster_size=MIN_CLUSTER_SIZE,
                                     cluster_metric=CLUSTER_METRIC, cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON)
    return hdbscan_params


def initialize_sqlserver():
    sqlserver_connection = SQLServerConnection(name=SQLSERVER_NAME, database=SQLSERVER_DATABASE,
                                               username=SQLSERVER_USERNAME, key=SQLSERVER_KEY, token=SQLSERVER_TOKEN)
    return sqlserver_connection


m = initialize_sqlserver()


parse = BirdNetParser(logger=initialize_logger(), audio_path=AUDIO_PATH, cluster_links=CLUSTER_LINKS,
                      min_confidence=MIN_CONFIDENCE, species_list=SPECIES_LIST, clips_path=CLIPS_PATH,
                      external_drive=EXTERNAL_DRIVE, detection_links=DETECTION_LINKS,
                      gap_tolerance_ms=GAP_TOLERANCE_MS, umap=initialize_umap(), umap_viz=initialize_umap_viz(),
                      hdbscan_clusters=initialize_hdbscan(), analysis_run_text=ANALYSIS_RUN_TEXT,
                      analyze_file_group=ANALYZE_FILE_GROUP, overlap=OVERLAP,
                      sqlserver_connection=initialize_sqlserver(), pinecone_key=PINECONE_KEY,
                      birdnet_model_version=BIRDNET_MODEL_VERSION, min_cluster_probability=MIN_CLUSTER_PROBABILITY,
                      species_ignore=SPECIES_IGNORE_2022_TAXONOMY, species_list_triage=SPECIES_LIST_TRIAGE,
                      min_confidence_triage=MIN_CONFIDENCE_TRIAGE)

clean = CleanSegments(logger=initialize_logger(), sqlserver_connection=initialize_sqlserver(),clips_path=CLIPS_PATH,
                  links_clusters=CLUSTER_LINKS, links_detections=DETECTION_LINKS, csv_path = CSV_PATH)

csv = clean.import_worksheets(mode='update')

#ids = clean.phase1_delete_files()
#clean.analyze_detections_discrepancies()
#clean.analyze_segment_discrepancies()
# todo the delete ids is broken
#clean.phase2_delete_db_rows(ids)
#parse.rename()
#parse.clusterer(site_list=[49])
#parse.triage_low_threshold(8)
#parse.import_file_batch() # does everything from files import, embedding, and detection segmentation
#parse.run_cluster_segmentation(1066)
#parse.detection_segmentation(23, 'Philippines_Cebu_Tapdasan-Farm-Kabacsanan_2026-09-26-081000_2026-09-26-081000')
# PHONE_MODEL must be in the Devices Table as Phone type.  Update Default LAT and LONG for your location.
# Should handle filenames right out of Merlin Music directory. Uncomment the oneline of code noted!
#parse.import_phone_batch()
#parse.carve_exemplar_clips(run_id=8, out_dir=TRIAGE_CLIPS, pad_s=0.5)

