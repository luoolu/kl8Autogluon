# KL8 40%+ / 45%+ 独立每日跟踪

固定事前规则：shrink40_14 / freq45_14；主池、各档前三池与严格交集全部保存首次号码。
本地开奖前记录与历史回填分列；只按精确issue结算，不用其他期或缺失结果代替。统计仅描述已记录表现，不保证下一期。

本地当日开奖前记录 94 期，其中已结算 93 期；回填/非当日记录 0 期。
目标期日错配记录 1 条，保留原推荐但排除成绩。

## 本地开奖前记录的已结算成绩

|对象|有效期数|平均命中|总体命中密度|40%+次数（同尺寸随机期望次数）|45%+次数（同尺寸随机期望次数）|
|---|---:|---:|---:|---:|---:|
|40% 收缩频率|93|5.043|25.22%|2/93（随机6.59）|0/93（随机1.96）|
|45% 频率|93|4.882|24.41%|4/93（随机6.59）|1/93（随机1.96）|
|两主规则严格交集|93|2.075|23.92%|19/93（随机19.67）|11/93（随机11.48）|
|40% 档前三池严格交集|82|0.744|23.28%|23/82（随机23.17）|21/82（随机20.51）|
|45% 档前三池严格交集|74|1.041|24.76%|19/74（随机19.53）|16/74（随机17.14）|
|两档去重后全部池严格交集|37|0.514|26.76%|12/37（随机10.58）|12/37（随机10.47）|

## 事前选前三池能否抓到赢家

逐期比较实际选择与从当日同一可选范围均匀抽取相同数量不同池的精确随机期望。基准池和推荐一起冻结；至少一池命中与单池密度分别报告，不能混用。

|规则|已结算期数|至少一池40%+：选择 / 随机|至少一池45%+：选择 / 随机|平均密度：选择 / 随机|
|---|---:|---:|---:|---:|
|shortlist40|93|18.28% / 20.23%|6.45% / 7.23%|24.87% / 25.26%|
|shortlist45|93|13.98% / 20.23%|6.45% / 7.23%|25.75% / 25.26%|

未满三池时按实际K比较；无有效池不入分母。小样本点估计不等于已验证提升。

## 互不重号三票（E148）

三张票两两不重号，只改变“至少一张达标”的概率，不改变每张票期望。实际次数与各期精确概率之和对比。

|已结算期数|至少一张40%+：实际 / 精确期望|至少一张45%+：实际 / 精确期望|每票命中密度（期望25%）|
|---:|---:|---:|---:|
|92|16 / 19.41|4 / 5.80|25.34%|

## 每日记录

|期号|日期|记录类别|40%主池|45%主池|两档全部池交集|结算|
|---|---|---|---|---|---|---|
|2027002|[2027-01-02](2027-01-02/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h64_w12|AG_DirectTabular_q0.1|空集（不补号）|待开奖|
|2027001|[2027-01-01](2027-01-01/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h64_w12|AG_DirectTabular_q0.1|空集（不补号）|7/20 / 2/20|
|2026351|[2026-12-31](2026-12-31/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h64_w12|AG_DirectTabular_q0.1|空集（不补号）|3/20 / 6/20|
|2026350|[2026-12-30](2026-12-30/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h64_w12|AG_DirectTabular_q0.1|空集（不补号）|3/20 / 5/20|
|2026349|[2026-12-29](2026-12-29/HIGH_HIT_40_45.md)|local_pre_draw|AG_Toto2_q0.6|AG_AutoETS_q0.6|空集（不补号）|5/20 / 4/20|
|2026348|[2026-12-28](2026-12-28/HIGH_HIT_40_45.md)|local_pre_draw|Sparse_Theta_s10|AG_AutoETS_q0.6|44|5/20 / 6/20|
|2026347|[2026-12-27](2026-12-27/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.6|AG_AutoETS_q0.6|59|4/20 / 4/20|
|2026346|[2026-12-26](2026-12-26/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.6|AG_AutoETS_q0.6|空集（不补号）|5/20 / 5/20|
|2026345|[2026-12-25](2026-12-25/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.6|AG_TemporalFusionTransformer_q0.3|09 63|5/20 / 6/20|
|2026344|[2026-12-24](2026-12-24/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_core15_nf5_20|AG_TemporalFusionTransformer_q0.3|05|6/20 / 5/20|
|2026343|[2026-12-23](2026-12-23/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_core15_nf5_20|AG_TemporalFusionTransformer_q0.3|空集（不补号）|4/20 / 3/20|
|2026342|[2026-12-22](2026-12-22/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_core15_nf5_20|AG_DirectTabular_q0.8|空集（不补号）|2/20 / 6/20|
|2026341|[2026-12-21](2026-12-21/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_h256_512_or_w15_50_vote20|AG_DirectTabular_q0.8|空集（不补号）|6/20 / 7/20|
|2026340|[2026-12-20](2026-12-20/HIGH_HIT_40_45.md)|local_pre_draw|AG_SeasonalNaive_q0.8|AG_TemporalFusionTransformer_q0.3|空集（不补号）|3/20 / 5/20|
|2026339|[2026-12-19](2026-12-19/HIGH_HIT_40_45.md)|local_pre_draw|AG_SeasonalNaive_q0.8|AG_WeightedEnsemble_qmean|空集（不补号）|6/20 / 2/20|
|2026338|[2026-12-18](2026-12-18/HIGH_HIT_40_45.md)|local_pre_draw|AG_SeasonalNaive_q0.8|AG_WeightedEnsemble_qmean|空集（不补号）|6/20 / 4/20|
|2026337|[2026-12-17](2026-12-17/HIGH_HIT_40_45.md)|local_pre_draw|AG_TemporalFusionTransformer_q0.3|AG_DeepAR_qmean|空集（不补号）|3/20 / 6/20|
|2026336|[2026-12-16](2026-12-16/HIGH_HIT_40_45.md)|local_pre_draw|AG_TemporalFusionTransformer_q0.3|AG_DeepAR_qmean|空集（不补号）|6/20 / 4/20|
|2026335|[2026-12-15](2026-12-15/HIGH_HIT_40_45.md)|local_pre_draw|AG_TemporalFusionTransformer_q0.3|AG_DeepAR_qmean|空集（不补号）|5/20 / 6/20|
|2026334|[2026-12-14](2026-12-14/HIGH_HIT_40_45.md)|local_pre_draw|AG_TemporalFusionTransformer_q0.3|AG_DeepAR_qmean|空集（不补号）|5/20 / 3/20|
|2026333|[2026-12-13](2026-12-13/HIGH_HIT_40_45.md)|local_pre_draw|AG_TemporalFusionTransformer_q0.3|AG_DeepAR_qmean|空集（不补号）|7/20 / 6/20|
|2026332|[2026-12-12](2026-12-12/HIGH_HIT_40_45.md)|local_pre_draw|AG_WeightedEnsemble_q0.1|AG_DeepAR_qmean|空集（不补号）|5/20 / 2/20|
|2026331|[2026-12-11](2026-12-11/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|AG_DeepAR_qmean|空集（不补号）|5/20 / 9/20|
|2026330|[2026-12-10](2026-12-10/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2_q0.2|AG_DeepAR_qmean|71|3/20 / 4/20|
|2026329|[2026-12-09](2026-12-09/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2_q0.2|AG_DeepAR_qmean|空集（不补号）|6/20 / 5/20|
|2026328|[2026-12-08](2026-12-08/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w20|AG_DeepAR_qmean|空集（不补号）|3/20 / 6/20|
|2026327|[2026-12-07](2026-12-07/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2SmallFineTuned_q0.8|AG_Chronos2SmallFineTuned_q0.8|空集（不补号）|6/20 / 6/20|
|2026326|[2026-12-06](2026-12-06/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.1|AG_DeepAR_qmean|空集（不补号）|4/20 / 3/20|
|2026325|[2026-12-05](2026-12-05/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.1|AG_RecursiveTabular_q0.5|空集（不补号）|7/20 / 6/20|
|2026324|[2026-12-04](2026-12-04/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.1|AG_DeepAR_qmean|08|5/20 / 5/20|
|2026323|[2026-12-03](2026-12-03/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.1|AG_DeepAR_qmean|空集（不补号）|6/20 / 6/20|
|2026322|[2026-12-02](2026-12-02/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.1|AG_DeepAR_qmean|空集（不补号）|6/20 / 6/20|
|2026321|[2026-12-01](2026-12-01/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.2|AG_DeepAR_qmean|空集（不补号）|5/20 / 5/20|
|2026320|[2026-11-30](2026-11-30/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.2|DensityOpt_nf_all_vote_20|空集（不补号）|6/20 / 5/20|
|2026319|[2026-11-29](2026-11-29/HIGH_HIT_40_45.md)|local_pre_draw|AG_RecursiveTabular_q0.2|DensityOpt_nf_all_vote_20|09 15|5/20 / 7/20|
|2026318|[2026-11-28](2026-11-28/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h128_w10|AG_SeasonalNaive_q0.1|空集（不补号）|3/20 / 4/20|
|2026317|[2026-11-27](2026-11-27/HIGH_HIT_40_45.md)|local_pre_draw|AG_DirectTabular_q0.7|DensityOpt_nf_all_vote_20|09|4/20 / 7/20|
|2026316|[2026-11-26](2026-11-26/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h256_w12|DensityOpt_nf_all_vote_20|空集（不补号）|5/20 / 5/20|
|2026315|[2026-11-25](2026-11-25/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_h256_w12|DensityOpt_nf_all_vote_20|15|6/20 / 6/20|
|2026314|[2026-11-24](2026-11-24/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_recency_d080_pure_20|DensityOpt_nf_all_vote_20|09|3/20 / 5/20|
|2026313|[2026-11-23](2026-11-23/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_recency_d080_pure_20|DensityOpt_nf_all_vote_20|空集（不补号）|7/20 / 4/20|
|2026312|[2026-11-22](2026-11-22/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_recency_d080_pure_20|DensityOpt_recency_d080_pure_20|54|6/20 / 6/20|
|2026311|[2026-11-21](2026-11-21/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h96_w50cov|xLSTM_cov_h96_w50cov|05 58|5/20 / 5/20|
|2026310|[2026-11-20](2026-11-20/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w60|LSTM_h64_w8|空集（不补号）|5/20 / 5/20|
|2026309|[2026-11-19](2026-11-19/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|xLSTM_cov_h96_w50cov|空集（不补号）|3/20 / 6/20|
|2026308|[2026-11-18](2026-11-18/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|xLSTM_cov_h96_w50cov|02 05|4/20 / 7/20|
|2026307|[2026-11-17](2026-11-17/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|AG_AutoETS_q0.3|空集（不补号）|8/20 / 4/20|
|2026306|[2026-11-16](2026-11-16/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|xLSTM_cov_h256_w60cov|空集（不补号）|5/20 / 6/20|
|2026305|[2026-11-15](2026-11-15/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|xLSTM_cov_h256_w60cov|63|5/20 / 3/20|
|2026304|[2026-11-14](2026-11-14/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.1|xLSTM_cov_h256_w60cov|50 63|6/20 / 3/20|
|2026303|[2026-11-13](2026-11-13/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h96_w10cov|xLSTM_cov_h256_w60cov|空集（不补号）|7/20 / 8/20|
|2026302|[2026-11-12](2026-11-12/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h64_w10cov|xLSTM_cov_h64_w50cov|空集（不补号）|5/20 / 5/20|
|2026301|[2026-11-11](2026-11-11/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|xLSTM_cov_h64_w50cov|空集（不补号）|3/20 / 5/20|
|2026300|[2026-11-10](2026-11-10/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|xLSTM_cov_h64_w50cov|空集（不补号）|4/20 / 6/20|
|2026299|[2026-11-09](2026-11-09/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|xLSTM_cov_h64_w50cov|空集（不补号）|5/20 / 4/20|
|2026298|[2026-11-08](2026-11-08/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|AG_DirectTabular_q0.5|空集（不补号）|6/20 / 3/20|
|2026297|[2026-11-07](2026-11-07/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|AG_DirectTabular_q0.5|空集（不补号）|4/20 / 5/20|
|2026296|[2026-11-06](2026-11-06/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|AG_AutoETS_q0.6|空集（不补号）|5/20 / 2/20|
|2026294|[2026-11-04](2026-11-04/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_h256w50_core15_cold5|DensityOpt_lstm_core15_cold5_vote20|27 56|3/20 / 3/20|
|2026293|[2026-11-03](2026-11-03/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_h256w50_core15_cold5|DensityOpt_lstm_core15_cold5_vote20|空集（不补号）|5/20 / 4/20|
|2026292|[2026-11-02](2026-11-02/HIGH_HIT_40_45.md)|local_pre_draw|AG_AutoETS_q0.4|DensityOpt_lstm_core15_cold5_vote20|空集（不补号）|6/20 / 4/20|
|2026291|[2026-11-01](2026-11-01/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_h256w50_core15_cold5|DensityOpt_lstm_core15_cold5_vote20|空集（不补号）|4/20 / 4/20|
|2026290|[2026-10-31](2026-10-31/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|AG_DirectTabular_q0.5|空集（不补号）|5/20 / 5/20|
|2026289|[2026-10-30](2026-10-30/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h256_w60cov|AG_DirectTabular_q0.5|空集（不补号）|5/20 / 5/20|
|2026288|[2026-10-29](2026-10-29/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|AG_DirectTabular_q0.5|07|8/20 / 4/20|
|2026287|[2026-10-28](2026-10-28/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_core15_cold5_vote20|DensityOpt_lstm_core15_cold5_vote20|15 46 50|3/20 / 3/20|
|2026286|[2026-10-27](2026-10-27/HIGH_HIT_40_45.md)|local_pre_draw|DensityOpt_lstm_core15_cold5_vote20|DensityOpt_lstm_core15_cold5_vote20|18|4/20 / 4/20|
|2026285|[2026-10-26](2026-10-26/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|DensityOpt_lstm_core15_cold5_vote20|07 59|6/20 / 8/20|
|2026283|[2026-10-24](2026-10-24/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|DensityOpt_lstm_core15_cold5_vote20|09 34 53|7/20 / 6/20|
|2026281|[2026-10-22](2026-10-22/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|AG_DeepAR_q0.2|12 54|5/20 / 5/20|
|2026280|[2026-10-21](2026-10-21/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|AG_DeepAR_q0.2|27|4/20 / 4/20|
|2026279|[2026-10-20](2026-10-20/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|LSTM_h128_w60|02|6/20 / 5/20|
|2026278|[2026-10-19](2026-10-19/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|LSTM_h128_w60|09 21 63|6/20 / 4/20|
|2026277|[2026-10-18](2026-10-18/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w30|LSTM_h128_w60|09|6/20 / 5/20|
|2026276|[2026-10-17](2026-10-17/HIGH_HIT_40_45.md)|local_pre_draw|AG_DeepAR_q0.2|LSTM_h128_w60|空集（不补号）|6/20 / 6/20|
|2026275|[2026-10-16](2026-10-16/HIGH_HIT_40_45.md)|local_pre_draw|AG_DirectTabular_q0.1|LSTM_h128_w60|05 53|4/20 / 2/20|
|2026274|[2026-10-15](2026-10-15/HIGH_HIT_40_45.md)|local_pre_draw|AG_DirectTabular_q0.1|LSTM_h128_w60|02 21 34|6/20 / 4/20|
|2026273|[2026-10-14](2026-10-14/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_h192_w7|LSTM_h256_w50|54|7/20 / 4/20|
|2026272|[2026-10-13](2026-10-13/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h64_w12|LSTM_h256_w50|02 09 12 15 27 53 54 63 71|3/20 / 3/20|
|2026271|[2026-10-12](2026-10-12/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h64_w12|LSTM_h256_w50|09 27 63 71|6/20 / 7/20|
|2026270|[2026-10-11](2026-10-11/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w30|LSTM_h256_w50|27 54 63 71|5/20 / 5/20|
|2026269|[2026-10-10](2026-10-10/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_h128_w7|DensityOpt_h256_or_w50_vote20|12 27 59|7/20 / 8/20|
|2026268|[2026-10-09](2026-10-09/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_h128_w7|DensityOpt_h256_or_w50_vote20|54|3/20 / 5/20|
|2026267|[2026-10-08](2026-10-08/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_h128_w7|DensityOpt_h256_or_w50_vote20|71|5/20 / 3/20|
|2026266|[2026-10-07](2026-10-07/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_h128_w7|FM_TimesFM3_zeroshot|空集（不补号）|5/20 / 7/20|
|2026265|[2026-10-06](2026-10-06/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h96_w12cov|FM_TimesFM3_zeroshot|空集（不补号）|5/20 / 4/20|
|2026264|[2026-10-01](2026-10-01/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h96_w12cov|AG_Chronos2SmallFineTuned_q0.2|空集（不补号）|无对应开奖（期日错配）|
|2026263|[2026-09-30](2026-09-30/HIGH_HIT_40_45.md)|local_pre_draw|xLSTM_cov_h96_w12cov|FM_TimesFM3_zeroshot|空集（不补号）|4/20 / 2/20|
|2026262|[2026-09-29](2026-09-29/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2SmallFineTuned_q0.7|AG_Chronos2SmallFineTuned_q0.7|14|6/20 / 6/20|
|2026261|[2026-09-28](2026-09-28/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2SmallFineTuned_q0.7|AG_Chronos2SmallFineTuned_q0.7|空集（不补号）|5/20 / 5/20|
|2026260|[2026-09-27](2026-09-27/HIGH_HIT_40_45.md)|local_pre_draw|AG_Chronos2SmallFineTuned_q0.7|AG_Chronos2SmallFineTuned_q0.7|空集（不补号）|6/20 / 6/20|
|2026259|[2026-09-26](2026-09-26/HIGH_HIT_40_45.md)|local_pre_draw|FM_TimesFM3_zeroshot|FM_TimesFM3_zeroshot|空集（不补号）|6/20 / 6/20|
|2026258|[2026-09-25](2026-09-25/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w20|FM_TimesFM3_zeroshot|空集（不补号）|7/20 / 6/20|
|2026257|[2026-09-24](2026-09-24/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w20|FM_TimesFM3_zeroshot|空集（不补号）|4/20 / 4/20|
|2026256|[2026-09-23](2026-09-23/HIGH_HIT_40_45.md)|local_pre_draw|LSTM_cov_h192_w40|LSTM_cov_h192_w40|53 59|4/20 / 4/20|

完整冻结号码、各档前三池逐池结算、命中交集和来源哈希见 `high_hit_40_45_history.json`。本地时间与哈希不等同第三方封存；历史回放与本表成绩分开。
