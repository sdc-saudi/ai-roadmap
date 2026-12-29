output "artifact_bucket_arn" {
  description = "ARN of the encrypted, versioned ML model artifact storage bucket."
  value       = aws_s3_bucket.ml_artifacts.arn
}

output "oidc_deploy_role_arn" {
  description = "Least-privilege OIDC IAM role ARN assumed by CI/CD pipelines."
  value       = aws_iam_role.ml_oidc_deployer.arn
}

output "gpu_node_group_name" {
  description = "Provisioned Kubernetes GPU node pool name."
  value       = aws_eks_node_group.ml_gpu_pool.node_group_name
}
