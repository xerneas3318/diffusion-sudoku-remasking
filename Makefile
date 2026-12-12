# Shortcuts for ./setup.sh and ./run.sh. `make help` lists the commands.
CMDS := check demo train eval speed selfcorrect compare selfcheck tasks all
.PHONY: setup help $(CMDS)

setup:
	./setup.sh

$(CMDS):
	./run.sh $@

help:
	./run.sh help
