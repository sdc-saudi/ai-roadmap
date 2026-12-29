variable "environment" {
  description = "Deployment environment label (staging or production)."
  type        = string
  default     = "production"
}

variable "region" {
  description = "Primary cloud region for ML serving workloads."
  type        = string
  default     = "me-central-1"
}

variable "artifact_bucket_name" {
  description = "Globally unique S3-compatible bucket name for immutable ONNX and MLflow artifacts."
  type        = string
  default     = "sdc-mlops-model-artifacts-prod"
}

variable "kms_key_arn" {
  description = "Customer-managed KMS key ARN used to encrypt model artifacts at rest."
  type        = string
  default     = "arn:aws:kms:me-central-1:111122223333:key/ml-artifacts-cmk"
}

variable "oidc_provider_arn" {
  description = "IAM OIDC identity provider ARN for keyless GitHub Actions workload identity."
  type        = string
  default     = "arn:aws:iam::111122223333:oidc-provider/token.actions.githubusercontent.com"
}

variable "github_repo_sub" {
  description = "Allowed GitHub repository subject claim for OIDC role assumption."
  type        = string
  default     = "repo:sdc-saudi/ai-roadmap:environment:production"
}

variable "eks_cluster_name" {
  description = "Managed Kubernetes cluster name hosting ML serving workloads."
  type        = string
  default     = "sdc-mlops-eks-prod"
}

variable "gpu_instance_type" {
  description = "GPU worker node instance type for inference pods."
  type        = string
  default     = "g6.xlarge"
}

variable "gpu_min_nodes" {
  description = "Minimum GPU worker nodes in the serving node pool."
  type        = number
  default     = 1
}

variable "gpu_desired_nodes" {
  description = "Initial desired GPU worker nodes in the serving node pool."
  type        = number
  default     = 2
}

variable "gpu_max_nodes" {
  description = "Maximum GPU worker nodes allowed for autoscaling."
  type        = number
  default     = 6
}
