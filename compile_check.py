import py_compile
import sys
try:
    py_compile.compile('group_project.py', doraise=True)
    print('COMPILE_OK')
except Exception as e:
    print('COMPILE_ERROR')
    import traceback
    traceback.print_exc()
    sys.exit(1)
