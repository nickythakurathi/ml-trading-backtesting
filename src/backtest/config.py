DATASETS = {
    "A_accounting": "/Users/nickythakurathi/Desktop/Dr. Ishita/Independent Study Dataset/modelA_accounting_ml_ready.csv",
    "M_market": "/Users/nickythakurathi/Desktop/Dr. Ishita/Independent Study Dataset/modelM_market_ml_ready.csv",
    "B_combined": "/Users/nickythakurathi/Desktop/Dr. Ishita/Independent Study Dataset/modelB_combined_ml_ready.csv",
}

TARGET = "ret_q_next"
ID_COL = "permno"
DATE_COL = "qdate"

TOP_Q = 0.9
BOT_Q = 0.1

COST_BPS_GRID = [0, 10, 25, 50]

OUT_DIR = "/Users/nickythakurathi/Desktop/Dr. Ishita/Independent Study Dataset"
FIG_DIR = "/Users/nickythakurathi/Desktop/Dr. Ishita/Independent Study Dataset"
