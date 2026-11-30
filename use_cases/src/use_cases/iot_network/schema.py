"""Input contract for the UCI RT-IoT2022 dataset."""

from pydantic import BaseModel, ConfigDict


class IotnwInputFeatures(BaseModel):
    """Network flow measurements and protocol attributes."""

    model_config = ConfigDict(allow_inf_nan=False)

    id_orig_p: int
    id_resp_p: int
    proto: str
    service: str
    flow_duration: float
    fwd_pkts_tot: int
    bwd_pkts_tot: int
    fwd_data_pkts_tot: int
    bwd_data_pkts_tot: int
    fwd_pkts_per_sec: float
    bwd_pkts_per_sec: float
    flow_pkts_per_sec: float
    down_up_ratio: float
    fwd_header_size_tot: int
    fwd_header_size_min: int
    fwd_header_size_max: int
    bwd_header_size_tot: int
    bwd_header_size_min: int
    bwd_header_size_max: int
    flow_fin_flag_count: int
    flow_syn_flag_count: int
    flow_rst_flag_count: int
    fwd_psh_flag_count: int
    bwd_psh_flag_count: int
    flow_ack_flag_count: int
    fwd_urg_flag_count: int
    bwd_urg_flag_count: int
    flow_cwr_flag_count: int
    flow_ece_flag_count: int
    fwd_pkts_payload_min: float
    fwd_pkts_payload_max: float
    fwd_pkts_payload_tot: float
    fwd_pkts_payload_avg: float
    fwd_pkts_payload_std: float
    bwd_pkts_payload_min: float
    bwd_pkts_payload_max: float
    bwd_pkts_payload_tot: float
    bwd_pkts_payload_avg: float
    bwd_pkts_payload_std: float
    flow_pkts_payload_min: float
    flow_pkts_payload_max: float
    flow_pkts_payload_tot: float
    flow_pkts_payload_avg: float
    flow_pkts_payload_std: float
    fwd_iat_min: float
    fwd_iat_max: float
    fwd_iat_tot: float
    fwd_iat_avg: float
    fwd_iat_std: float
    bwd_iat_min: float
    bwd_iat_max: float
    bwd_iat_tot: float
    bwd_iat_avg: float
    bwd_iat_std: float
    flow_iat_min: float
    flow_iat_max: float
    flow_iat_tot: float
    flow_iat_avg: float
    flow_iat_std: float
    payload_bytes_per_second: float
    fwd_subflow_pkts: float
    bwd_subflow_pkts: float
    fwd_subflow_bytes: float
    bwd_subflow_bytes: float
    fwd_bulk_bytes: float
    bwd_bulk_bytes: float
    fwd_bulk_packets: float
    bwd_bulk_packets: float
    fwd_bulk_rate: float
    bwd_bulk_rate: float
    active_min: float
    active_max: float
    active_tot: float
    active_avg: float
    active_std: float
    idle_min: float
    idle_max: float
    idle_tot: float
    idle_avg: float
    idle_std: float
    fwd_init_window_size: int
    bwd_init_window_size: int
    fwd_last_window_size: int
