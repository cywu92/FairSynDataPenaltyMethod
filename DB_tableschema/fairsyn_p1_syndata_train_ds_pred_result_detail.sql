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
-- Table structure for table `p1_syndata_train_ds_pred_result_detail`
--

DROP TABLE IF EXISTS `p1_syndata_train_ds_pred_result_detail`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `p1_syndata_train_ds_pred_result_detail` (
  `id` int NOT NULL,
  `init_num` int NOT NULL,
  `client_id` int NOT NULL,
  `ds_training_type` varchar(45) NOT NULL,
  `loss` decimal(27,17) DEFAULT NULL,
  `cov_s_pred` decimal(27,17) DEFAULT NULL,
  `corr_s_pred` decimal(27,17) DEFAULT NULL,
  `overall_acc` decimal(6,4) DEFAULT NULL,
  `overall_TP` int DEFAULT NULL,
  `overall_TN` int DEFAULT NULL,
  `overall_FP` int DEFAULT NULL,
  `overall_FN` int DEFAULT NULL,
  `overall_cnt` int DEFAULT NULL,
  `priv_acc` decimal(6,4) DEFAULT NULL,
  `priv_TP` int DEFAULT NULL,
  `priv_TN` int DEFAULT NULL,
  `priv_FP` int DEFAULT NULL,
  `priv_FN` int DEFAULT NULL,
  `priv_cnt` int DEFAULT NULL,
  `upriv_acc` decimal(6,4) DEFAULT NULL,
  `upriv_TP` int DEFAULT NULL,
  `upriv_TN` int DEFAULT NULL,
  `upriv_FP` int DEFAULT NULL,
  `upriv_FN` int DEFAULT NULL,
  `upriv_cnt` int DEFAULT NULL,
  `date_time` datetime DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`,`init_num`,`client_id`,`ds_training_type`),
  KEY `idx_p1_syndata_1` (`id`,`init_num`,`ds_training_type`),
  CONSTRAINT `p1_syndata_train_ds_pred_result_detail_FK1` FOREIGN KEY (`id`) REFERENCES `p1_syndata_main_record` (`id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2025-09-06  0:22:49
