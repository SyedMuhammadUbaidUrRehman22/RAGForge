"""The showcase: a deterministic corpus, a load generator, and a scripted demonstration.

Nothing else in the package imports this one. It uses the same services, commands, and
worker processes a deployment does; faults are injected from here (`faulty_worker`), so no
production code knows about them.
"""
