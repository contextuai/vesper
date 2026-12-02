import { api } from "@/lib/transport";

export interface DiscoveredTool {
  name: string;
  description?: string;
  input_schema?: Record<string, unknown>;
  operation_type?: string;
  method?: string;
  path?: string;
  display_name?: string;
  tags?: string[];
  risk?: string;
  default_policy?: string;
}

export interface DiscoveredMethod {
  method: string;
  description?: string;
  risk?: "read" | "write" | "destructive" | string;
  detected?: boolean;
  default_policy?: "allow" | "block" | string;
}

export interface ToolPolicy {
  blocked_tools?: string[];
  allowed_tools?: string[];
  discovered_tools?: DiscoveredTool[];
  allowed_methods?: string[];
  blocked_methods?: string[];
}

export interface Persona {
  id: string;
  name: string;
  description: string;
  type?: string;
  persona_type_id?: string;
  system_prompt?: string;
  tool_policy?: ToolPolicy;
  credentials?: Record<string, unknown>;
  icon?: string;
  category?: string;
  is_active?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface CreatePersonaRequest {
  name: string;
  description: string;
  persona_type_id: string;
  user_id?: string;
  credentials?: Record<string, unknown>;
  tool_policy?: ToolPolicy;
  category?: string;
  icon?: string;
  status?: string;
  // Desktop-only convenience fields (mapped before sending)
  type?: string;
  system_prompt?: string;
}

export interface CredentialField {
  name: string;
  label: string;
  placeholder?: string;
  type: "text" | "email" | "password" | "number" | "boolean" | "textarea" | "select" | "url";
  required: boolean;
  options?: string[];
}

export interface PersonaType {
  id: string;
  name: string;
  description: string;
  category: string;
  icon?: string;
  enabled: boolean;
  credentialFields?: CredentialField[];
}

export async function getPersonaTypes(): Promise<PersonaType[]> {
  const { data } = await api.get<{ persona_types: PersonaType[] } | PersonaType[]>("/persona-types/");
  if (Array.isArray(data)) return data;
  return (data as { persona_types: PersonaType[] }).persona_types ?? [];
}

export async function getPersonas(): Promise<Persona[]> {
  const { data } = await api.get<{ personas: Persona[] } | Persona[]>("/personas/");
  if (Array.isArray(data)) return data;
  return (data as { personas: Persona[] }).personas ?? [];
}

export async function getPersona(id: string, includeCredentials = false): Promise<Persona> {
  const qs = includeCredentials ? "?include_credentials=true" : "";
  const { data } = await api.get<Persona>(`/personas/${id}${qs}`);
  return data;
}

export async function createPersona(persona: CreatePersonaRequest): Promise<Persona> {
  const payload: Record<string, unknown> = {
    name: persona.name,
    description: persona.description,
    persona_type_id: persona.persona_type_id || persona.type || "generic",
    user_id: persona.user_id || "desktop-user",
    credentials: persona.credentials ?? {},
    system_prompt: persona.system_prompt,
    tool_policy: persona.tool_policy,
    icon: persona.icon,
    status: persona.status || "active",
  };
  if (persona.category !== undefined) {
    payload.category = persona.category;
  }
  const { data } = await api.post<Persona>("/personas/", payload);
  return data;
}

export async function updatePersona(id: string, persona: Partial<CreatePersonaRequest>): Promise<Persona> {
  const payload: Record<string, unknown> = {
    name: persona.name,
    description: persona.description,
    persona_type_id: persona.persona_type_id || persona.type,
    credentials: persona.credentials,
    system_prompt: persona.system_prompt,
    tool_policy: persona.tool_policy,
    icon: persona.icon,
    status: persona.status,
  };
  if (persona.category !== undefined) {
    payload.category = persona.category;
  }
  const { data } = await api.put<Persona>(`/personas/${id}`, payload);
  return data;
}

export async function deletePersona(id: string): Promise<void> {
  await api.delete(`/personas/${id}`);
}

export interface TestConnectionResult {
  success: boolean;
  message?: string;
  error?: string;
  response_time_ms?: number;
  details?: Record<string, unknown>;
}

export async function testConnection(
  personaTypeId: string,
  credentials: Record<string, unknown>,
): Promise<TestConnectionResult> {
  const { data } = await api.post<TestConnectionResult>("/personas/test-connection", {
    persona_type_id: personaTypeId,
    credentials,
  });
  return data;
}
