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
-- Table structure for table `p1_syndata_lbfgs_run_log`
--

DROP TABLE IF EXISTS `p1_syndata_lbfgs_run_log`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `p1_syndata_lbfgs_run_log` (
  `id` int NOT NULL,
  `init_num` int NOT NULL,
  `client_id` int NOT NULL,
  `data_type` varchar(45) NOT NULL,
  `outer_iter` int NOT NULL,
  `epoch` int NOT NULL,
  `batch` int NOT NULL,
  `state_n_iter` int NOT NULL,
  `num_old` int DEFAULT NULL,
  `loss` decimal(27,17) DEFAULT NULL,
  `t` decimal(27,17) DEFAULT NULL,
  `H_diag` decimal(27,17) DEFAULT NULL,
  `ys` decimal(27,17) DEFAULT NULL,
  `yy` decimal(27,17) DEFAULT NULL,
  `ro` decimal(35,17) DEFAULT NULL,
  `y_abmax` decimal(27,17) DEFAULT NULL,
  `s_abmax` decimal(27,17) DEFAULT NULL,
  `d_abmax` decimal(27,17) DEFAULT NULL,
  `grad_abmax` decimal(27,17) DEFAULT NULL,
  `prev_grad_abmax` decimal(27,17) DEFAULT NULL,
  `after_t` decimal(27,17) DEFAULT NULL,
  `after_gtd` decimal(27,17) DEFAULT NULL,
  `after_d_abmax` decimal(27,17) DEFAULT NULL,
  `ls_t` decimal(27,17) DEFAULT NULL,
  `ls_loss` decimal(27,17) DEFAULT NULL,
  `ls_grad_abmax` decimal(27,17) DEFAULT NULL,
  `ls_x_max` decimal(27,17) DEFAULT NULL,
  `ls_x_min` decimal(27,17) DEFAULT NULL,
  `ls_memo` varchar(1000) DEFAULT NULL,
  `step_memo` varchar(1000) DEFAULT NULL,
  `memo` varchar(1000) DEFAULT NULL,
  `date_time` datetime DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`,`init_num`,`data_type`,`outer_iter`,`epoch`,`batch`,`state_n_iter`,`client_id`)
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
