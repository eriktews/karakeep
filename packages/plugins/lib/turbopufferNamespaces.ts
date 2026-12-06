// Namespace layout shared by the turbopuffer search and vector store plugins.
//
// Every user gets these namespaces:
// - `${prefix}-${userId}` holds the full-text documents (search worker).
// - `${prefix}-vec-${userId}` holds the rich search-profile embeddings.
// - `${prefix}-vec-similar-${userId}` holds the lean similar-articles vectors.
//
// They're kept apart because the workers write independently and turbopuffer's
// `upsert_rows` replaces whole rows (and `patch_rows` can't write vectors), so
// sharing rows would make each writer wipe the other's attributes. The two
// vector profiles also live in separate namespaces because vector columns are
// fixed when a namespace is created, and installations predating the similar
// profile already have a single-column search namespace.

// turbopuffer namespace names must match this pattern.
const NAMESPACE_NAME_REGEX = /^[A-Za-z0-9\-_.]{1,128}$/;
// Karakeep user ids are cuid2s. Not allowing `-` or `.` keeps the layout
// unambiguous, which is what lets clearIndex() tell the namespaces apart (and
// never touch namespaces of another prefix that starts with this one).
const USER_ID_REGEX = /^[A-Za-z0-9_]+$/;
const VECTOR_INFIX = "vec";
const SIMILAR_INFIX = "similar";

export type VectorNamespaceSlot = "search" | "similar";

function validated(name: string): string {
  if (!NAMESPACE_NAME_REGEX.test(name)) {
    throw new Error(
      `[turbopuffer] Invalid namespace name "${name}": it must match ${NAMESPACE_NAME_REGEX}`,
    );
  }
  return name;
}

function validatedUserId(userId: string): string {
  if (!USER_ID_REGEX.test(userId)) {
    throw new Error(
      `[turbopuffer] Unsupported user id "${userId}": it must match ${USER_ID_REGEX}`,
    );
  }
  return userId;
}

export function fullTextNamespace(prefix: string, userId: string): string {
  return validated(`${prefix}-${validatedUserId(userId)}`);
}

function vectorHead(prefix: string, slot: VectorNamespaceSlot): string {
  return slot === "similar"
    ? `${prefix}-${VECTOR_INFIX}-${SIMILAR_INFIX}-`
    : `${prefix}-${VECTOR_INFIX}-`;
}

export function vectorNamespace(
  prefix: string,
  userId: string,
  slot: VectorNamespaceSlot = "search",
): string {
  return validated(`${vectorHead(prefix, slot)}${validatedUserId(userId)}`);
}

function hasUserIdAfter(namespace: string, head: string): boolean {
  return (
    namespace.startsWith(head) &&
    USER_ID_REGEX.test(namespace.slice(head.length))
  );
}

export function isFullTextNamespace(
  prefix: string,
  namespace: string,
): boolean {
  return hasUserIdAfter(namespace, `${prefix}-`);
}

export function isVectorNamespace(
  prefix: string,
  namespace: string,
  slot: VectorNamespaceSlot = "search",
): boolean {
  return hasUserIdAfter(namespace, vectorHead(prefix, slot));
}

export function vectorNamespacesPrefix(
  prefix: string,
  slot: VectorNamespaceSlot = "search",
): string {
  return vectorHead(prefix, slot);
}
