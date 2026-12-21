#!/bin/bash
# Canary в тени (ADR-026): после освобождения GPU цепочками (r3_chain.done) поднять оба model-сервера:
# прод 8793 (hard1-s1337, v4) и тень 8794 (soup3-s1337, tokenizer.model); политика берёт shadow из configs/router.yaml.
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/r3_chain.done ]; do sleep 120; done
sleep 30
systemctl --user reset-failed archspine-router-model.service archspine-router-model-shadow.service 2>/dev/null
systemctl --user start archspine-router-model.service archspine-router-model-shadow.service
sleep 60
for p in 8793 8794; do curl -s -m 5 http://127.0.0.1:$p/health | head -c 200; echo " <- :$p"; done > $R/canary_status.txt 2>&1
date > $R/canary_started.done
