-- MySQL dump 10.13  Distrib 8.0.38, for Win64 (x86_64)
--
-- Host: localhost    Database: fairsyn
-- ------------------------------------------------------
-- Server version	8.0.37

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

--
-- Temporary view structure for view `v_p1_syndata_pred_fair_result`
--

DROP TABLE IF EXISTS `v_p1_syndata_pred_fair_result`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_pred_fair_result` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `ds_training_type`,
 1 AS `te_loss`,
 1 AS `tr_loss`,
 1 AS `te_overall_acc`,
 1 AS `tr_overall_acc`,
 1 AS `te_cov`,
 1 AS `tr_cov`,
 1 AS `te_corr`,
 1 AS `tr_corr`,
 1 AS `te_SP`,
 1 AS `tr_SP`,
 1 AS `te_EO`,
 1 AS `tr_EO`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_train_r_result`
--

DROP TABLE IF EXISTS `v_p1_syndata_train_r_result`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_train_r_result`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_train_r_result` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `init_xhat`,
 1 AS `init_shat_yhat`,
 1 AS `init_theta`,
 1 AS `ds_training_type`,
 1 AS `loss`,
 1 AS `cov_s_pred`,
 1 AS `corr_s_pred`,
 1 AS `SP`,
 1 AS `EO`,
 1 AS `overall_acc`,
 1 AS `overall_TP_rate`,
 1 AS `overall_TN_rate`,
 1 AS `overall_FP_rate`,
 1 AS `overall_FN_rate`,
 1 AS `overall_pred_P`,
 1 AS `overall_pred_N`,
 1 AS `priv_acc`,
 1 AS `priv_TP_rate`,
 1 AS `priv_TN_rate`,
 1 AS `priv_FP_rate`,
 1 AS `priv_FN_rate`,
 1 AS `priv_pred_P`,
 1 AS `priv_pred_N`,
 1 AS `upriv_acc`,
 1 AS `upriv_TP_rate`,
 1 AS `upriv_TN_rate`,
 1 AS `upriv_FP_rate`,
 1 AS `upriv_FN_rate`,
 1 AS `upriv_pred_P`,
 1 AS `upriv_pred_N`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_test_r_result_fl`
--

DROP TABLE IF EXISTS `v_p1_syndata_test_r_result_fl`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_test_r_result_fl`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_test_r_result_fl` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `round_k`,
 1 AS `loss`,
 1 AS `cov_s_pred`,
 1 AS `corr_s_pred`,
 1 AS `SP`,
 1 AS `EO`,
 1 AS `overall_acc`,
 1 AS `overall_TP_rate`,
 1 AS `overall_TN_rate`,
 1 AS `overall_FP_rate`,
 1 AS `overall_FN_rate`,
 1 AS `overall_pred_P`,
 1 AS `overall_pred_N`,
 1 AS `priv_acc`,
 1 AS `priv_TP_rate`,
 1 AS `priv_TN_rate`,
 1 AS `priv_FP_rate`,
 1 AS `priv_FN_rate`,
 1 AS `priv_pred_P`,
 1 AS `priv_pred_N`,
 1 AS `upriv_acc`,
 1 AS `upriv_TP_rate`,
 1 AS `upriv_TN_rate`,
 1 AS `upriv_FP_rate`,
 1 AS `upriv_FN_rate`,
 1 AS `upriv_pred_P`,
 1 AS `upriv_pred_N`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_test_r_result`
--

DROP TABLE IF EXISTS `v_p1_syndata_test_r_result`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_test_r_result`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_test_r_result` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `init_xhat`,
 1 AS `init_shat_yhat`,
 1 AS `init_theta`,
 1 AS `ds_training_type`,
 1 AS `loss`,
 1 AS `cov_s_pred`,
 1 AS `corr_s_pred`,
 1 AS `SP`,
 1 AS `EO`,
 1 AS `overall_acc`,
 1 AS `overall_TP_rate`,
 1 AS `overall_TN_rate`,
 1 AS `overall_FP_rate`,
 1 AS `overall_FN_rate`,
 1 AS `overall_pred_P`,
 1 AS `overall_pred_N`,
 1 AS `priv_acc`,
 1 AS `priv_TP_rate`,
 1 AS `priv_TN_rate`,
 1 AS `priv_FP_rate`,
 1 AS `priv_FN_rate`,
 1 AS `priv_pred_P`,
 1 AS `priv_pred_N`,
 1 AS `upriv_acc`,
 1 AS `upriv_TP_rate`,
 1 AS `upriv_TN_rate`,
 1 AS `upriv_FP_rate`,
 1 AS `upriv_FN_rate`,
 1 AS `upriv_pred_P`,
 1 AS `upriv_pred_N`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_pred_fair_result_fl`
--

DROP TABLE IF EXISTS `v_p1_syndata_pred_fair_result_fl`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result_fl`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_pred_fair_result_fl` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `round_k`,
 1 AS `te_loss`,
 1 AS `tr_loss`,
 1 AS `te_overall_acc`,
 1 AS `tr_overall_acc`,
 1 AS `te_cov`,
 1 AS `tr_cov`,
 1 AS `te_corr`,
 1 AS `tr_corr`,
 1 AS `te_SP`,
 1 AS `tr_SP`,
 1 AS `te_EO`,
 1 AS `tr_EO`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_train_r_result_fl`
--

DROP TABLE IF EXISTS `v_p1_syndata_train_r_result_fl`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_train_r_result_fl`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_train_r_result_fl` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `round_k`,
 1 AS `loss`,
 1 AS `cov_s_pred`,
 1 AS `corr_s_pred`,
 1 AS `SP`,
 1 AS `EO`,
 1 AS `overall_acc`,
 1 AS `overall_TP_rate`,
 1 AS `overall_TN_rate`,
 1 AS `overall_FP_rate`,
 1 AS `overall_FN_rate`,
 1 AS `overall_pred_P`,
 1 AS `overall_pred_N`,
 1 AS `priv_acc`,
 1 AS `priv_TP_rate`,
 1 AS `priv_TN_rate`,
 1 AS `priv_FP_rate`,
 1 AS `priv_FN_rate`,
 1 AS `priv_pred_P`,
 1 AS `priv_pred_N`,
 1 AS `upriv_acc`,
 1 AS `upriv_TP_rate`,
 1 AS `upriv_TN_rate`,
 1 AS `upriv_FP_rate`,
 1 AS `upriv_FN_rate`,
 1 AS `upriv_pred_P`,
 1 AS `upriv_pred_N`*/;
SET character_set_client = @saved_cs_client;

--
-- Temporary view structure for view `v_p1_syndata_pred_fair_result_final_fl`
--

DROP TABLE IF EXISTS `v_p1_syndata_pred_fair_result_final_fl`;
/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result_final_fl`*/;
SET @saved_cs_client     = @@character_set_client;
/*!50503 SET character_set_client = utf8mb4 */;
/*!50001 CREATE VIEW `v_p1_syndata_pred_fair_result_final_fl` AS SELECT 
 1 AS `id`,
 1 AS `init_num`,
 1 AS `client_id`,
 1 AS `round_k`,
 1 AS `te_loss`,
 1 AS `tr_loss`,
 1 AS `te_overall_acc`,
 1 AS `tr_overall_acc`,
 1 AS `te_cov`,
 1 AS `tr_cov`,
 1 AS `te_corr`,
 1 AS `tr_corr`,
 1 AS `te_SP`,
 1 AS `tr_SP`,
 1 AS `te_EO`,
 1 AS `tr_EO`*/;
SET character_set_client = @saved_cs_client;

--
-- Final view structure for view `v_p1_syndata_pred_fair_result`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_pred_fair_result` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`a`.`ds_training_type` AS `ds_training_type`,`a`.`loss` AS `te_loss`,`b`.`loss` AS `tr_loss`,(`a`.`overall_acc` * 100) AS `te_overall_acc`,(`b`.`overall_acc` * 100) AS `tr_overall_acc`,`a`.`cov_s_pred` AS `te_cov`,`b`.`cov_s_pred` AS `tr_cov`,`a`.`corr_s_pred` AS `te_corr`,`b`.`corr_s_pred` AS `tr_corr`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `te_SP`,abs((((`b`.`priv_TP` + `b`.`priv_FP`) / nullif(`b`.`priv_cnt`,0)) - ((`b`.`upriv_TP` + `b`.`upriv_FP`) / nullif(`b`.`upriv_cnt`,0)))) AS `tr_SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `te_EO`,abs(((`b`.`priv_TP` / (`b`.`priv_TP` + `b`.`priv_FN`)) - (`b`.`upriv_TP` / (`b`.`upriv_TP` + `b`.`upriv_FN`)))) AS `tr_EO` from (`p1_syndata_test_ds_pred_result_detail` `a` left join `p1_syndata_train_ds_pred_result_detail` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`) and (`a`.`client_id` = `b`.`client_id`) and (`a`.`ds_training_type` = `b`.`ds_training_type`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_train_r_result`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_train_r_result`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_train_r_result` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`b`.`init_xhat` AS `init_xhat`,`b`.`init_shat_yhat` AS `init_shat_yhat`,`b`.`init_theta` AS `init_theta`,`a`.`ds_training_type` AS `ds_training_type`,`a`.`loss` AS `loss`,`a`.`cov_s_pred` AS `cov_s_pred`,`a`.`corr_s_pred` AS `corr_s_pred`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `EO`,(`a`.`overall_acc` * 100) AS `overall_acc`,((`a`.`overall_TP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TP_rate`,((`a`.`overall_TN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TN_rate`,((`a`.`overall_FP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FP_rate`,((`a`.`overall_FN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FN_rate`,(((`a`.`overall_TP` + `a`.`overall_FP`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_P`,(((`a`.`overall_TN` + `a`.`overall_FN`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_N`,(`a`.`priv_acc` * 100) AS `priv_acc`,((`a`.`priv_TP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TP_rate`,((`a`.`priv_TN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TN_rate`,((`a`.`priv_FP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FP_rate`,((`a`.`priv_FN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FN_rate`,(((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_P`,(((`a`.`priv_TN` + `a`.`priv_FN`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_N`,(`a`.`upriv_acc` * 100) AS `upriv_acc`,((`a`.`upriv_TP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TP_rate`,((`a`.`upriv_TN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TN_rate`,((`a`.`upriv_FP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FP_rate`,((`a`.`upriv_FN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FN_rate`,(((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_P`,(((`a`.`upriv_TN` + `a`.`upriv_FN`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_N` from (`p1_syndata_train_ds_pred_result_detail` `a` left join `p1_syndata_sub_record` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_test_r_result_fl`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_test_r_result_fl`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_test_r_result_fl` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`a`.`round_k` AS `round_k`,`a`.`loss` AS `loss`,`a`.`cov_s_pred` AS `cov_s_pred`,`a`.`corr_s_pred` AS `corr_s_pred`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `EO`,(`a`.`overall_acc` * 100) AS `overall_acc`,((`a`.`overall_TP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TP_rate`,((`a`.`overall_TN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TN_rate`,((`a`.`overall_FP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FP_rate`,((`a`.`overall_FN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FN_rate`,(((`a`.`overall_TP` + `a`.`overall_FP`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_P`,(((`a`.`overall_TN` + `a`.`overall_FN`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_N`,(`a`.`priv_acc` * 100) AS `priv_acc`,((`a`.`priv_TP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TP_rate`,((`a`.`priv_TN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TN_rate`,((`a`.`priv_FP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FP_rate`,((`a`.`priv_FN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FN_rate`,(((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_P`,(((`a`.`priv_TN` + `a`.`priv_FN`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_N`,(`a`.`upriv_acc` * 100) AS `upriv_acc`,((`a`.`upriv_TP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TP_rate`,((`a`.`upriv_TN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TN_rate`,((`a`.`upriv_FP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FP_rate`,((`a`.`upriv_FN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FN_rate`,(((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_P`,(((`a`.`upriv_TN` + `a`.`upriv_FN`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_N` from (`p1_syndata_test_ds_pred_result_detail_fl` `a` left join `p1_syndata_sub_record` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_test_r_result`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_test_r_result`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_test_r_result` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`b`.`init_xhat` AS `init_xhat`,`b`.`init_shat_yhat` AS `init_shat_yhat`,`b`.`init_theta` AS `init_theta`,`a`.`ds_training_type` AS `ds_training_type`,`a`.`loss` AS `loss`,`a`.`cov_s_pred` AS `cov_s_pred`,`a`.`corr_s_pred` AS `corr_s_pred`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `EO`,(`a`.`overall_acc` * 100) AS `overall_acc`,((`a`.`overall_TP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TP_rate`,((`a`.`overall_TN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TN_rate`,((`a`.`overall_FP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FP_rate`,((`a`.`overall_FN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FN_rate`,(((`a`.`overall_TP` + `a`.`overall_FP`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_P`,(((`a`.`overall_TN` + `a`.`overall_FN`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_N`,(`a`.`priv_acc` * 100) AS `priv_acc`,((`a`.`priv_TP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TP_rate`,((`a`.`priv_TN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TN_rate`,((`a`.`priv_FP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FP_rate`,((`a`.`priv_FN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FN_rate`,(((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_P`,(((`a`.`priv_TN` + `a`.`priv_FN`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_N`,(`a`.`upriv_acc` * 100) AS `upriv_acc`,((`a`.`upriv_TP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TP_rate`,((`a`.`upriv_TN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TN_rate`,((`a`.`upriv_FP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FP_rate`,((`a`.`upriv_FN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FN_rate`,(((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_P`,(((`a`.`upriv_TN` + `a`.`upriv_FN`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_N` from (`p1_syndata_test_ds_pred_result_detail` `a` left join `p1_syndata_sub_record` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_pred_fair_result_fl`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result_fl`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_pred_fair_result_fl` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`a`.`round_k` AS `round_k`,`a`.`loss` AS `te_loss`,`b`.`loss` AS `tr_loss`,(`a`.`overall_acc` * 100) AS `te_overall_acc`,(`b`.`overall_acc` * 100) AS `tr_overall_acc`,`a`.`cov_s_pred` AS `te_cov`,`b`.`cov_s_pred` AS `tr_cov`,`a`.`corr_s_pred` AS `te_corr`,`b`.`corr_s_pred` AS `tr_corr`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `te_SP`,abs((((`b`.`priv_TP` + `b`.`priv_FP`) / nullif(`b`.`priv_cnt`,0)) - ((`b`.`upriv_TP` + `b`.`upriv_FP`) / nullif(`b`.`upriv_cnt`,0)))) AS `tr_SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `te_EO`,abs(((`b`.`priv_TP` / (`b`.`priv_TP` + `b`.`priv_FN`)) - (`b`.`upriv_TP` / (`b`.`upriv_TP` + `b`.`upriv_FN`)))) AS `tr_EO` from (`p1_syndata_test_ds_pred_result_detail_fl` `a` left join `p1_syndata_train_ds_pred_result_detail_fl` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`) and (`a`.`client_id` = `b`.`client_id`) and (`a`.`round_k` = `b`.`round_k`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_train_r_result_fl`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_train_r_result_fl`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_train_r_result_fl` AS select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`a`.`round_k` AS `round_k`,`a`.`loss` AS `loss`,`a`.`cov_s_pred` AS `cov_s_pred`,`a`.`corr_s_pred` AS `corr_s_pred`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `EO`,(`a`.`overall_acc` * 100) AS `overall_acc`,((`a`.`overall_TP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TP_rate`,((`a`.`overall_TN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_TN_rate`,((`a`.`overall_FP` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FP_rate`,((`a`.`overall_FN` / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_FN_rate`,(((`a`.`overall_TP` + `a`.`overall_FP`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_P`,(((`a`.`overall_TN` + `a`.`overall_FN`) / nullif(`a`.`overall_cnt`,0)) * 100) AS `overall_pred_N`,(`a`.`priv_acc` * 100) AS `priv_acc`,((`a`.`priv_TP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TP_rate`,((`a`.`priv_TN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_TN_rate`,((`a`.`priv_FP` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FP_rate`,((`a`.`priv_FN` / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_FN_rate`,(((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_P`,(((`a`.`priv_TN` + `a`.`priv_FN`) / nullif(`a`.`priv_cnt`,0)) * 100) AS `priv_pred_N`,(`a`.`upriv_acc` * 100) AS `upriv_acc`,((`a`.`upriv_TP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TP_rate`,((`a`.`upriv_TN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_TN_rate`,((`a`.`upriv_FP` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FP_rate`,((`a`.`upriv_FN` / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_FN_rate`,(((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_P`,(((`a`.`upriv_TN` + `a`.`upriv_FN`) / nullif(`a`.`upriv_cnt`,0)) * 100) AS `upriv_pred_N` from (`p1_syndata_train_ds_pred_result_detail_fl` `a` left join `p1_syndata_sub_record_fl` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`)))) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;

--
-- Final view structure for view `v_p1_syndata_pred_fair_result_final_fl`
--

/*!50001 DROP VIEW IF EXISTS `v_p1_syndata_pred_fair_result_final_fl`*/;
/*!50001 SET @saved_cs_client          = @@character_set_client */;
/*!50001 SET @saved_cs_results         = @@character_set_results */;
/*!50001 SET @saved_col_connection     = @@collation_connection */;
/*!50001 SET character_set_client      = utf8mb4 */;
/*!50001 SET character_set_results     = utf8mb4 */;
/*!50001 SET collation_connection      = utf8mb4_0900_ai_ci */;
/*!50001 CREATE ALGORITHM=UNDEFINED */
/*!50013 DEFINER=`root`@`localhost` SQL SECURITY DEFINER */
/*!50001 VIEW `v_p1_syndata_pred_fair_result_final_fl` AS with `max_rounds` as (select `p1_syndata_test_ds_pred_result_detail_fl`.`id` AS `id`,`p1_syndata_test_ds_pred_result_detail_fl`.`init_num` AS `init_num`,`p1_syndata_test_ds_pred_result_detail_fl`.`client_id` AS `client_id`,max(`p1_syndata_test_ds_pred_result_detail_fl`.`round_k`) AS `max_round_k` from `p1_syndata_test_ds_pred_result_detail_fl` group by `p1_syndata_test_ds_pred_result_detail_fl`.`id`,`p1_syndata_test_ds_pred_result_detail_fl`.`init_num`,`p1_syndata_test_ds_pred_result_detail_fl`.`client_id`) select `a`.`id` AS `id`,`a`.`init_num` AS `init_num`,`a`.`client_id` AS `client_id`,`a`.`round_k` AS `round_k`,`a`.`loss` AS `te_loss`,`b`.`loss` AS `tr_loss`,(`a`.`overall_acc` * 100) AS `te_overall_acc`,(`b`.`overall_acc` * 100) AS `tr_overall_acc`,`a`.`cov_s_pred` AS `te_cov`,`b`.`cov_s_pred` AS `tr_cov`,`a`.`corr_s_pred` AS `te_corr`,`b`.`corr_s_pred` AS `tr_corr`,abs((((`a`.`priv_TP` + `a`.`priv_FP`) / nullif(`a`.`priv_cnt`,0)) - ((`a`.`upriv_TP` + `a`.`upriv_FP`) / nullif(`a`.`upriv_cnt`,0)))) AS `te_SP`,abs((((`b`.`priv_TP` + `b`.`priv_FP`) / nullif(`b`.`priv_cnt`,0)) - ((`b`.`upriv_TP` + `b`.`upriv_FP`) / nullif(`b`.`upriv_cnt`,0)))) AS `tr_SP`,abs(((`a`.`priv_TP` / (`a`.`priv_TP` + `a`.`priv_FN`)) - (`a`.`upriv_TP` / (`a`.`upriv_TP` + `a`.`upriv_FN`)))) AS `te_EO`,abs(((`b`.`priv_TP` / (`b`.`priv_TP` + `b`.`priv_FN`)) - (`b`.`upriv_TP` / (`b`.`upriv_TP` + `b`.`upriv_FN`)))) AS `tr_EO` from (`p1_syndata_test_ds_pred_result_detail_fl` `a` left join `p1_syndata_train_ds_pred_result_detail_fl` `b` on(((`a`.`id` = `b`.`id`) and (`a`.`init_num` = `b`.`init_num`) and (`a`.`client_id` = `b`.`client_id`) and (`a`.`round_k` = `b`.`round_k`)))) where (`a`.`id`,`a`.`init_num`,`a`.`client_id`,`a`.`round_k`) in (select `max_rounds`.`id`,`max_rounds`.`init_num`,`max_rounds`.`client_id`,`max_rounds`.`max_round_k` from `max_rounds`) */;
/*!50001 SET character_set_client      = @saved_cs_client */;
/*!50001 SET character_set_results     = @saved_cs_results */;
/*!50001 SET collation_connection      = @saved_col_connection */;
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2025-09-06  0:22:49
