
# Model Selection and Pricing

Before exploring the technical details and development processes, it is important to address several foundational considerations that will guide our decision-making and development strategy.

These considerations include:

- Choosing between self-hosting an LLM and accessing a model through an API.
- Selecting the most suitable LLM for the project.
- Understanding token usage and its implications.
- Evaluating model pricing and operational costs.
- Comparing different LLMs available in the market.

---

## 1. Self-Hosting vs. API Access

Large Language Models (LLMs), such as OpenAI's GPT and Google's Gemini, are important components of modern AI applications, particularly those involving natural language processing (NLP).

Other language models, such as Google's BERT, are also widely used for NLP tasks.

When integrating a language model into our interview simulator, we face a fundamental decision: should we host a model ourselves or access one through an API provided by platforms such as OpenAI, Google Cloud, or Hugging Face?

### Self-Hosting an LLM

Self-hosting involves deploying a model on your own infrastructure or within a cloud environment that you manage.

This approach provides greater control over model performance, customization, infrastructure, and data privacy.

Self-hosting can also allow developers to fine-tune models according to specific project requirements and maintain greater control over sensitive data.

However, this approach requires substantial computational resources. Running and maintaining large models often requires high-performance GPUs and sufficient storage.

As the project grows, increasing user demand and additional model training or fine-tuning requirements may increase computational expenses.

#### Advantages of Self-Hosting

- Greater control over model configuration and performance.
- Greater flexibility when customizing and fine-tuning models.
- Greater control over sensitive data.
- Reduced dependence on external API providers.

#### Disadvantages of Self-Hosting

- Potentially high computational and infrastructure costs.
- Hardware and storage requirements.
- Ongoing model and infrastructure maintenance.
- Additional responsibility for scalability.
- Greater technical expertise requirements.

Managing a model internally requires knowledge of artificial intelligence, machine learning, server management, and network security.

For beginners who lack advanced technical expertise or substantial infrastructure, self-hosting can become a significant challenge.

Self-hosting may be suitable for specialized applications, niche chatbots, or tools operating within controlled environments.

However, its suitability depends on the project's computational requirements, available resources, privacy requirements, and scalability needs.

### Accessing LLMs Through APIs

Another approach is to access LLMs through APIs offered by third-party providers.

This approach can significantly simplify the model integration process.

API access generally does not require specialized hardware or extensive knowledge of neural network development, making it an accessible entry point for new LLM developers.

#### Advantages of API Access

- Simplified model integration.
- No need to maintain specialized hardware.
- Easy access to advanced LLM technology.
- Scalability to accommodate growing user demand.
- Flexible pricing based on project requirements and usage.

#### Disadvantages of API Access

- Dependence on external service availability.
- Potential data privacy and security concerns.
- Dependence on provider policies and pricing.
- Limited control over the underlying model.
- Potentially high costs as usage increases.

Introducing an external service creates dependencies that could affect the application if the provider experiences outages, changes its policies, or modifies its pricing.

Additionally, customization options may be more limited compared with self-hosting.

### Choosing Between Self-Hosting and API Access

Choosing between self-hosting and API access is an important step in the planning process.

The decision should consider:

- Application-specific requirements.
- Available computational resources.
- Technical expertise.
- Development stage.
- Budget.
- Scalability requirements.

For developers who are new to building LLM-powered applications, starting with an API can simplify development and reduce initial infrastructure requirements.

This approach aligns with the requirements of our interview simulator, so we decided to use an API.

---

## 2. Selecting the Right Language Model

Selecting the appropriate language model is another important consideration when developing an LLM-powered application.

This strategic decision can significantly influence the application's functionality, user experience, performance, and overall success.

One important factor is whether the model is open-source, open-weight, or closed-source.

### Open-Source and Open-Weight Models

Open-source and open-weight models provide varying levels of public access to model weights, source code, and other resources.

Depending on their licensing agreements, these models may also be used for commercial purposes.

One of their most significant advantages is flexibility.

Depending on the model and its license, developers may be able to:

- Fine-tune the model.
- Modify the model.
- Fork available source code.
- Integrate the model into existing systems.
- Customize the model for specific application requirements.

Examples of publicly available language models discussed in this lesson include:

- BERT
- GPT-2
- Mistral
- Llama 2
- BART
- Falcon

Not all publicly available models meet the same definition of open-source software. Their licensing terms and available resources should be reviewed individually.

### Model Parameters

When selecting a language model, it is important to consider the number of model parameters.

The number of parameters is often included in the model's name.

For example:

- 8B represents 8 billion parameters.

Parameters are learned numerical values that influence how a model processes information and generates predictions.

The number of parameters can influence a model's capacity to capture complex patterns and relationships within data.

Generally, larger models may have a greater capacity to learn complex relationships, but they also tend to require more computational resources.

For example, an 8-billion-parameter model would require approximately 8 GB of memory to store its model weights if each parameter occupies one byte.

Additional memory would be required for inference operations and other runtime requirements.

### Model Size and Performance

A larger number of parameters does not necessarily guarantee better performance.

Without sufficient high-quality training data and effective training techniques, a larger model may not outperform a smaller model.

When evaluating model performance, it is important to consider:

- Number of model parameters.
- Size of the training dataset.
- Quality of the training data.
- Effectiveness of the training process.
- Number of training tokens.
- Computational requirements.

The number of training tokens a model encounters during training can influence its ability to perform effectively across different tasks.

Models trained on large, high-quality datasets may perform better across a variety of applications.

Smaller models may be easier to manage and more cost-efficient, but they may not provide the performance required for certain complex applications.

### Performance Benchmarks and Leaderboards

Performance benchmarks and leaderboards can help developers compare different language models.

Benchmarks evaluate a model's ability to perform various tasks, while leaderboards rank models according to their performance on selected evaluations.

One example discussed in this lesson is Hugging Face's Open LLM Leaderboard.

It provides a reference for comparing language models based on benchmark performance.

However, benchmark results should be considered alongside the specific requirements of the application.

### Closed-Source Models

Closed-source models generally do not provide public access to their underlying model weights or complete implementation.

These models are commonly accessed through APIs provided by their developers.

They offer a convenient way to integrate advanced AI capabilities into applications without requiring extensive machine learning expertise or specialized infrastructure.

Examples of closed-source models discussed in this lesson include:

- GPT-4
- GPT-4o
- Gemini
- Claude

Like open-source and open-weight models, closed-source models contain learned parameters that influence their performance.

However, developers generally cannot directly access or modify these underlying parameters.

Instead, API providers may allow developers to adjust generation settings or choose from predefined configuration options.

Some providers may also offer limited fine-tuning capabilities.

#### Advantages of Closed-Source Models

- Convenient API access.
- Reduced infrastructure maintenance.
- Scalability.
- Access to advanced model capabilities.
- Reduced technical requirements.

#### Disadvantages of Closed-Source Models

- Limited control over underlying model parameters.
- Limited customization compared with self-hosted models.
- Dependence on external providers.
- Usage-based costs that may increase as the application grows.

### Evaluating Model Performance

When selecting a language model, it is important to evaluate several performance indicators.

#### Fluency

Fluency refers to the model's ability to generate natural, readable, and grammatically appropriate text.

#### Coherence

Coherence refers to the model's ability to generate logically consistent responses that maintain context.

#### Accuracy

Accuracy refers to the model's ability to provide factually correct and relevant responses.

This is particularly important in applications where misinformation could have significant consequences.

#### Bias

Evaluating bias helps determine whether a model's responses contain or reinforce unfair stereotypes.

#### Safety

Safety involves evaluating whether a model generates harmful or inappropriate content.

Considering these factors helps developers select a model that aligns with their application's requirements.

### Selecting GPT-4o for Our Project

After considering these factors and deciding to access a model through an API, we selected GPT-4o for our interview simulator during the course.

The GPT family of models has demonstrated strong performance across various natural language processing applications.

Although GPT models may not outperform every other language model in every category, their versatility and effectiveness in natural language understanding and generation make them suitable for our project's requirements.

Another advantage of using OpenAI is the availability of different model variants, allowing developers to select models according to specific use cases.

### Balancing Performance and Cost

Pricing is another important factor when developing an LLM-powered application.

Our goal is to create an innovative and accessible product for a broad audience.

As the number of users increases, model usage and associated costs may also increase.

Accessing advanced language models can become expensive, potentially limiting the application's accessibility and growth.

By carefully selecting model variants according to specific application requirements, we can manage costs while maintaining the necessary level of performance.

---

## 3. Tokens and Token Usage

Tokens are fundamental units of information used by language models to process and generate text.

They serve as the building blocks of a model's vocabulary, allowing the model to interpret and generate language.

A token may represent:

- A complete word.
- Part of a word.
- A single character.
- Punctuation or other text elements.

For example, depending on the tokenizer, the word "running" might be divided into two tokens:

- `run`
- `ning`

### Tokenization

Tokenization is the process of dividing a sentence or larger piece of text into smaller units called tokens.

This process converts text into units that the model can process, allowing it to learn and recognize patterns within language.

### Estimating Token Counts

Token counts vary depending on the tokenizer, language, and structure of the text.

For English text, common approximate estimates include:

| Text Length | Approximate Token Count |
| --- | ---: |
| 4 characters | 1 token |
| 3/4 of a word | 1 token |
| 75 words | 100 tokens |
| 1-2 sentences | 30 tokens |
| 1 paragraph | 100 tokens |
| 1,500 words | 2,000 tokens |

These values are estimates rather than exact conversions.

Each piece of text processed or generated by a model contributes to token usage.

This includes:

- User prompts.
- Model-generated responses.

Monitoring token usage is important for managing and optimizing the financial costs of integrating LLMs into applications.

### Context Window

The context window represents the maximum amount of information, measured in tokens, that a model can consider within a single interaction.

The available context may include both input and generated output tokens, depending on the model and provider.

For example, consider a hypothetical model with a context window of 500 tokens.

If the input contains 600 tokens, it exceeds the model's available context capacity.

Depending on the implementation, the request may be rejected or some of the input may be removed before processing.

The model cannot directly consider information that is not included in its available context.

### Token Limits

Token limits define the maximum number of tokens that can be processed or generated within an interaction.

These limits may be established by the model architecture or the service provider to manage computational requirements and operational costs.

A model may have limits for:

- Input tokens.
- Output tokens.
- Combined input and output tokens.

The distribution of tokens between the prompt and the response can significantly influence the usefulness of an interaction.

### Token Allocation Scenarios

Consider a hypothetical model with a combined input and output token limit of 4,000 tokens.

The following scenarios demonstrate how different prompt lengths can affect the available space for model-generated responses.

#### Scenario 1: Balanced Prompt and Response

- Input tokens: 2,000
- Available output tokens: 2,000

Both the prompt and response receive approximately 50% of the available token capacity.

This arrangement may provide sufficient space for detailed instructions and a comprehensive response.

#### Scenario 2: Short Prompt

- Input tokens: 500
- Available output tokens: 3,500

A shorter prompt leaves more tokens available for the model's response.

This arrangement is useful when the instructions are straightforward but the desired output is relatively detailed.

#### Scenario 3: Long Prompt

- Input tokens: 3,000
- Available output tokens: 1,000

A longer prompt leaves only 25% of the total token capacity available for the response.

This may limit the model's ability to provide a detailed answer.

The model may generate a shorter response or fail to complete the desired output within the available token budget.

#### Scenario 4: Prompt Approaching the Token Limit

When a prompt approaches the maximum token limit, very little capacity remains for the model-generated response.

This can result in:

- Short or incomplete responses.
- Truncated outputs.
- Missing important information.
- Responses that end before the intended task is completed.
- Requests being rejected if the model's limits are exceeded.

### Token Allocation Summary

| Scenario | Input Tokens | Available Output Tokens |
| --- | ---: | ---: |
| Balanced prompt and response | 2,000 | 2,000 |
| Short prompt | 500 | 3,500 |
| Long prompt | 3,000 | 1,000 |
| Prompt approaching the limit | Nearly 4,000 | Very limited |

These examples assume a shared token limit without a separate, lower maximum output limit.

Understanding these limitations helps developers create more effective prompts while managing token usage and preserving sufficient capacity for meaningful responses.

---

## 4. Model Pricing

Model pricing is an important consideration that directly affects an application's financial feasibility and scalability.

Two common approaches to managing LLM costs are:

- Model hosting.
- Pay-per-token API access.

### Model Hosting Costs

Hosting a language model involves running the model on your own hardware or using a cloud computing service such as Amazon Web Services (AWS).

This approach can involve significant expenses related to:

- Computational resources.
- GPU infrastructure.
- Data storage.
- Infrastructure maintenance.
- Model management.

For example, hosting a large publicly available model such as Falcon 180B on a cloud platform could potentially cost thousands of dollars per week in computational and storage expenses, depending on the infrastructure and usage requirements.

This can make self-hosting financially challenging for applications that are still in the early stages of development.

### Pay-Per-Token Pricing

Pay-per-token pricing allows developers to access language models through APIs and pay according to the number of tokens processed or generated.

This approach can be more accessible for applications that are just getting started because costs are directly associated with usage.

Model pricing varies depending on the provider and selected model.

Smaller models are generally less expensive to access than larger or more advanced models.

However, developers must balance cost against the level of performance required by the application.

### Cost Estimation Example

Consider a hypothetical chatbot application serving 1,000 users.

Assume that each user submits an average of seven queries.

This results in:

- Number of users: 1,000
- Average queries per user: 7
- Total model executions: 7,000

Calculation:

`1,000 × 7 = 7,000 executions`

The example discussed in the course also considers approximately:

- 3,000 input tokens.
- 2,000 output tokens.

Using the GPT-4 pricing example presented in the lesson, the estimated total cost was $315.

This historical estimate demonstrates how model usage and token consumption can influence application costs.

The exact cost depends on how the input and output tokens are distributed across requests and the applicable model pricing.

### Reducing Model Costs

There are several ways to reduce the financial costs associated with LLM usage.

One approach is to select a less expensive model when advanced capabilities are not necessary.

For example, the course compared GPT-4 with GPT-3.5 Turbo.

According to the historical pricing example, switching to GPT-3.5 Turbo could reduce costs substantially for the same workload.

However, selecting a less expensive model may also affect the chatbot's performance and capabilities.

This demonstrates the importance of balancing:

- Model performance.
- Token consumption.
- Application requirements.
- Operational costs.
- Scalability.

Whether developers choose to host their own models or access models through pay-per-token APIs, the financial implications of each approach should be carefully evaluated.

---

## 5. Final Model Selection for Our Project

After evaluating the advantages and disadvantages of different approaches, we can select the most suitable model for our interview simulator.

### Choosing API Access

Our initial goal is to access a language model without requiring specialized hardware or advanced neural network expertise.

This leads us to the decision to use an API rather than hosting a model locally.

API access simplifies the development process and reduces initial infrastructure requirements, making it a financially accessible option for our project.

### Choosing a Closed-Source Model

When selecting a model from the available API-accessible options, we must also consider whether to use an open-source, open-weight, or closed-source model.

Based on the technical considerations discussed throughout this section, we decided to use a closed-source model from OpenAI's GPT family.

The reasons for this decision include:

- Reliable performance across various applications.
- Available technical support and documentation.
- Access to model updates.
- Simplified integration.
- Reduced infrastructure maintenance.
- Lower initial infrastructure costs.

### Future Development Strategy

Starting with an API-based approach allows us to test our business idea with lower initial fixed costs and less infrastructure development.

If users respond positively and the project gains traction, we can explore additional options.

These options may include:

- Customizing a publicly available model.
- Fine-tuning a model for application-specific requirements.
- Self-hosting a model.
- Optimizing model performance.
- Reducing long-term operational costs.

This phased development strategy allows us to validate the application concept quickly while keeping future options open for scalability, customization, and improvement.