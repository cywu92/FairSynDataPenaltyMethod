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
-- Table structure for table `p1_syndata_outer_run_log_detail`
--

DROP TABLE IF EXISTS `p1_syndata_outer_run_log_detail`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `p1_syndata_outer_run_log_detail` (
  `id` int NOT NULL,
  `init_num` int NOT NULL,
  `client_id` int NOT NULL,
  `outer_iter` int NOT NULL,
  `obj_val` decimal(27,17) DEFAULT NULL,
  `norm_grad_2_P_xhat` decimal(27,17) DEFAULT NULL,
  `norm_grad_infty_P_xhat` decimal(27,17) DEFAULT NULL,
  `maxabs_x_xhat_diff` decimal(27,17) DEFAULT NULL,
  `minabs_x_xhat_diff` decimal(27,17) DEFAULT NULL,
  `rho_o` varchar(10) DEFAULT NULL,
  `rho_s` varchar(10) DEFAULT NULL,
  `constr_val_orig` decimal(27,17) DEFAULT NULL,
  `constr_val_syn` decimal(27,17) DEFAULT NULL,
  `alpha_xhat` varchar(7) DEFAULT NULL,
  `sub_final_obj` decimal(27,17) DEFAULT NULL,
  `sub_norm_grad_2` decimal(27,17) DEFAULT NULL,
  `sub_norm_grad_infty` decimal(27,17) DEFAULT NULL,
  `sub_total_update` int DEFAULT NULL,
  `sub_runtime` time(3) DEFAULT NULL,
  `sub_memo` varchar(150) DEFAULT NULL,
  `linear_system_flag` varchar(45) DEFAULT NULL,
  `final_run_k_flag` varchar(1) DEFAULT NULL,
  `runtime` time(3) DEFAULT NULL,
  `status` varchar(10) DEFAULT NULL,
  `memo` varchar(150) DEFAULT NULL,
  `date_time` datetime DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`,`init_num`,`client_id`,`outer_iter`),
  CONSTRAINT `p1_syndata_outer_run_log_detail_FK1` FOREIGN KEY (`id`) REFERENCES `p1_syndata_main_record` (`id`) ON DELETE CASCADE ON UPDATE CASCADE,
  CONSTRAINT `p1_syndata_outer_run_log_detail_FK2` FOREIGN KEY (`id`, `init_num`) REFERENCES `p1_syndata_sub_record` (`id`, `init_num`) ON DELETE CASCADE ON UPDATE CASCADE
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

-- Dump completed on 2025-09-06  0:22:48
