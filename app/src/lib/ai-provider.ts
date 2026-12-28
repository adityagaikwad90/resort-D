export type AIProvider = 'bedrock' | 'openrouter';

export function getAIProvider(): AIProvider {
  const provider = (process.env.AI_PROVIDER || 'bedrock').trim().toLowerCase();

  if (provider !== 'bedrock' && provider !== 'openrouter') {
    throw new Error(
      `Invalid AI_PROVIDER "${provider}". Use "bedrock" or "openrouter".`
    );
  }

  if (provider === 'openrouter') {
    if (!process.env.OPENROUTER_API_KEY) {
      throw new Error('OPENROUTER_API_KEY is required when AI_PROVIDER=openrouter');
    }

    if (!process.env.OPENROUTER_MODEL) {
      throw new Error('OPENROUTER_MODEL is required when AI_PROVIDER=openrouter');
    }
  }

  return provider;
}
