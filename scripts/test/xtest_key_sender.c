/* Simulation-only helper: inject X11 events into the focused Gazebo GUI.
 * It is not built or installed with qbot2e_sim and must never be used as an
 * expert operator input source. */
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The runtime libXtst is installed; declare the one function we need because
 * the development header is not present in this environment. */
extern Bool XTestFakeKeyEvent(Display *, unsigned int, Bool, unsigned long);
extern Bool XTestFakeMotionEvent(Display *, int, int, int, unsigned long);
extern Bool XTestFakeButtonEvent(Display *, unsigned int, Bool, unsigned long);

static Window find_window_by_name(Display *display, Window root, const char *needle) {
  char *name = NULL;
  if (XFetchName(display, root, &name) != 0 && name != NULL) {
    const int found = strstr(name, needle) != NULL;
    XFree(name);
    if (found) return root;
  }

  Window root_return, parent_return, *children = NULL;
  unsigned int child_count = 0;
  if (XQueryTree(display, root, &root_return, &parent_return, &children, &child_count) == 0)
    return None;
  Window found = None;
  for (unsigned int i = 0; i < child_count && found == None; ++i)
    found = find_window_by_name(display, children[i], needle);
  if (children != NULL) XFree(children);
  return found;
}

static int focus_window_by_name(Display *display, const char *needle) {
  Window window = find_window_by_name(display, DefaultRootWindow(display), needle);
  if (window == None) {
    fprintf(stderr, "no X11 window title contains '%s'\n", needle);
    return 1;
  }
  XRaiseWindow(display, window);
  XSetInputFocus(display, window, RevertToPointerRoot, CurrentTime);
  XSync(display, False);
  fprintf(stderr, "focused X11 window 0x%lx matching '%s'\n", window, needle);
  return 0;
}

int main(int argc, char **argv) {
  Display *display = XOpenDisplay(NULL);
  if (display == NULL) { fprintf(stderr, "cannot open X display\n"); return 2; }
  if (argc == 2 && strcmp(argv[1], "focus-loss") == 0) {
    XSetInputFocus(display, PointerRoot, RevertToPointerRoot, CurrentTime);
    XSync(display, False);
    XCloseDisplay(display);
    return 0;
  }
  if (argc == 3 && strcmp(argv[1], "focus-title") == 0) {
    const int status = focus_window_by_name(display, argv[2]);
    XCloseDisplay(display);
    return status;
  }
  if (argc == 4 && strcmp(argv[1], "click") == 0) {
    const int x = atoi(argv[2]);
    const int y = atoi(argv[3]);
    if (x < 0 || y < 0) {
      fprintf(stderr, "click coordinates must be non-negative\n");
      XCloseDisplay(display);
      return 2;
    }
    XTestFakeMotionEvent(display, DefaultScreen(display), x, y, CurrentTime);
    XTestFakeButtonEvent(display, 1, True, CurrentTime);
    XTestFakeButtonEvent(display, 1, False, CurrentTime);
    XSync(display, False);
    XCloseDisplay(display);
    return 0;
  }
  if (argc != 3 || strcmp(argv[1], "tap") != 0) {
    fprintf(stderr, "usage: %s tap <keysym> | %s focus-loss | %s focus-title <text> | %s click <x> <y>\n", argv[0], argv[0], argv[0], argv[0]);
    XCloseDisplay(display);
    return 2;
  }
  KeySym symbol = XStringToKeysym(argv[2]);
  KeyCode code = XKeysymToKeycode(display, symbol);
  if (symbol == NoSymbol || code == 0) { fprintf(stderr, "unknown keysym\n"); XCloseDisplay(display); return 2; }
  XTestFakeKeyEvent(display, code, True, CurrentTime);
  XSync(display, False);
  usleep(100000);
  XTestFakeKeyEvent(display, code, False, CurrentTime);
  XSync(display, False);
  XCloseDisplay(display);
  return 0;
}
