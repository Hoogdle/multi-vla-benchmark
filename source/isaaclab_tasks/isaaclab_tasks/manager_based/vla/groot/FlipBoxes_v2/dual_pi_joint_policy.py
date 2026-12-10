"""PI0.5 uses the paired 6D Cartesian/READY contract with explicit provenance."""
from .dual_groot_communication_policy import DualGrootCommunicationPolicy


class DualPiCommunicationPolicy(DualGrootCommunicationPolicy):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        try:
            self.server_provenance={}
            for agent,client in self.clients.items():
                metadata=client.call('get_metadata')
                if (metadata.get('backend')!='pi05' or metadata.get('agent')!=agent
                        or metadata.get('action')!='cartesian6_plus_READY' or metadata.get('ik') is not True
                        or not metadata.get('checkpoint')):
                    raise ValueError(f'Wrong PI0.5 server or execution contract for {agent}: {metadata}')
                self.server_provenance[agent]=metadata
        except BaseException:
            self.close();raise
