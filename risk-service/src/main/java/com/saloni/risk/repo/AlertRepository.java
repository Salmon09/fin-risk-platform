package com.saloni.risk.repo;

import com.saloni.risk.model.Alert;
import com.saloni.risk.model.AlertStatus;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface AlertRepository extends JpaRepository<Alert, Long> {
    List<Alert> findByStatusOrderByCreatedAtDesc(AlertStatus status);
    List<Alert> findTop100ByOrderByCreatedAtDesc();
    boolean existsByTxnId(String txnId);
}
