#!/usr/bin/env bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_roulette_predictor.py --server.port $PORT --server.address 0.0.0.0
