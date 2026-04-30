from pydantic import BaseModel, Field

class InferenceResponse(BaseModel):
    """
    Schema for the final prediction response returned to the frontend UI.
    """
    efficientnet_prob: float = Field(..., description="Probability score from EfficientNet-B5 (Level 0)")
    swin_prob: float = Field(..., description="Probability score from Swin Transformer (Level 0)")
    rf_prob: float = Field(..., description="Probability score from Random Forest (Level 0)")
    meta_score: float = Field(..., description="Weighted synthesis score from LightGBM (Level 1)")
    final_decision: str = Field(..., description="BENIGN or MALIGNANT based on threshold")
    risk_threshold: int = Field(..., description="The clinical DCA threshold used for this decision")

class HealthCheckResponse(BaseModel):
    """
    Schema for the health check endpoint.
    """
    status: str
    version: str